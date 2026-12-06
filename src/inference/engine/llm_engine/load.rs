//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

/// If `arch` is phi2-class AND a projector blob was located for this
/// model, load the CLIP vision tower and return a `GenericHeteroVision`
/// variant. Otherwise (text-only model, no projector, or non-phi2 arch)
/// return the plain `GenericHetero(text)`. A CLIP load failure is
/// non-fatal: it falls back to text-only so a corrupt projector doesn't
/// take down the entire LM load.
/// Last-resort CPU placement for a generic-arch GGUF. Re-parses the
/// mmap (the prior `Content` was consumed by the failed GPU attempt),
/// builds an all-CPU plan, and forces kv_quant off (Q8/Q4 KV require
/// CUDA). Used by the load-time OOM-recovery ladder when neither the
/// optimistic single-GPU placement nor a forced CUDA split fits.
/// Where a generic transformer's weights come from. The hetero route plans the placement
/// and recovers from out-of-memory the same way for every source; only reading a layer
/// differs.
pub(crate) enum GenericWeights<'a> {
    Gguf {
        mmap_bytes: &'a [u8],
        mmap: &'a std::sync::Arc<memmap2::Mmap>,
    },
    /// A split GGUF set: one model across several files, each listing only the tensors it
    /// carries, read as one source.
    GgufSplit {
        split: &'a crate::tensor::quantized::gguf_source::SplitGguf,
    },
    Awq {
        dir: &'a str,
        shards: &'a [String],
    },
}

impl GenericWeights<'_> {
    /// The model built on `plan`, its embedding table on the first layer's card when
    /// `stem_on_card` says the plan holds room for it there.
    pub(crate) fn build(
        &self,
        cuda_devices: &std::collections::HashMap<usize, Device>,
        plan: &crate::inference::place::layer_executor::HeteroPlan,
        kv_quant: KvQuant,
        max_kv_seq_len: Option<usize>,
        stem_on_card: bool,
        draft_resident: bool,
    ) -> crate::tensor::Result<GenericHeteroTransformer> {
        match self {
            GenericWeights::Gguf { mmap_bytes, mmap } => {
                let content = gguf_file::Content::read_mapped(
                    &mut Cursor::new(*mmap_bytes),
                    (*mmap).clone(),
                )?;
                GenericHeteroTransformer::from_gguf_placed(
                    content,
                    mmap_bytes,
                    cuda_devices,
                    plan,
                    kv_quant,
                    max_kv_seq_len,
                    stem_on_card,
                    draft_resident,
                )
            }
            GenericWeights::GgufSplit { split } => GenericHeteroTransformer::from_split_gguf(
                split,
                cuda_devices,
                plan,
                kv_quant,
                max_kv_seq_len,
                stem_on_card,
                draft_resident,
            ),
            GenericWeights::Awq { dir, shards } => {
                use crate::inference::load::awq_loader as awql;
                let quantized = awql::parse_config_json(dir)
                    .map_err(|e| crate::tensor::Error::msg(e.to_string()))?
                    .quantized;
                if quantized {
                    let cfg = awql::parse_config_json(dir)
                        .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
                    if !crate::inference::load::hf_config::hf_class(&cfg.hf_arch)
                        .is_some_and(|c| c.awq)
                    {
                        return Err(crate::tensor::Error::msg(format!(
                            "a quantised checkpoint of class {} is not read; its dense weights are",
                            cfg.hf_arch
                        )));
                    }
                    return GenericHeteroTransformer::from_awq_safetensors(
                        dir,
                        shards,
                        cuda_devices,
                        plan,
                        kv_quant,
                        max_kv_seq_len,
                    );
                }
                // A dense checkpoint: the header is read as the quantised route reads it, the
                // tensors are mapped under the names the loader asks for.
                let cfg = awql::parse_config_json(dir)
                    .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
                let (header, _) = awq_checkpoint(dir, plan.level)
                    .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
                let ck = crate::inference::generic_transformer::DenseCheckpoint::open(
                    &header, shards, &cfg, plan.level,
                )?;
                GenericHeteroTransformer::from_dense_checkpoint(
                    &ck,
                    cuda_devices,
                    plan,
                    kv_quant,
                    max_kv_seq_len,
                    stem_on_card,
                    draft_resident,
                )
            }
        }
    }

    /// Bytes the embedding table takes on a card: zero, since a table is read row by row from
    /// the file's own blocks on the host and no source places it on a card.
    pub(super) fn stem_bytes(&self, _content: &gguf_file::Content) -> u64 {
        0
    }

    /// Each block's `(dense bytes, routed expert bytes)`, the experts being the stacked
    /// `_exps` tensors. `None` when the source cannot say or holds no routed experts.
    pub(super) fn layer_dense_and_expert_bytes(
        &self,
        content: &gguf_file::Content,
        layers: usize,
    ) -> Option<Vec<(u64, u64)>> {
        match self {
            GenericWeights::Gguf { .. } | GenericWeights::GgufSplit { .. } => {
                let mut out = vec![(0u64, 0u64); layers];
                for (name, t) in &content.tensor_infos {
                    let Some(rest) = name.strip_prefix("blk.") else {
                        continue;
                    };
                    let Some((idx, tail)) = rest.split_once('.') else {
                        continue;
                    };
                    let Some(slot) = idx.parse::<usize>().ok().and_then(|i| out.get_mut(i)) else {
                        continue;
                    };
                    let bytes = t.size_in_bytes() as u64;
                    if is_routed_expert_tensor(tail) {
                        slot.1 += bytes;
                    } else {
                        slot.0 += bytes;
                    }
                }
                out.iter().any(|&(_, e)| e > 0).then_some(out)
            }
            GenericWeights::Awq { .. } => None,
        }
    }

    /// Bytes of the repeating blocks and of the output head, as the cards will hold them.
    /// `None` when the source cannot say, and the file size stands in.
    ///
    /// With `share`, the layers `[from, to)` of a stack of `layers`: the blocks of those layers
    /// alone, and the head only when the share ends the stack.
    /// The projections count in the formats they are held in at `level`.
    pub(super) fn block_and_head_bytes(
        &self,
        content: &gguf_file::Content,
        share: Option<(usize, usize)>,
        layers: usize,
        level: crate::inference::engine::llm_engine::Fidelity,
    ) -> Option<(u64, u64)> {
        let in_share = |name: &str| -> bool {
            let Some((from, to)) = share else {
                return true;
            };
            name.strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(idx, _)| idx.parse::<usize>().ok())
                .is_some_and(|i| (from..to).contains(&i))
        };
        let holds_head = share.is_none_or(|(_, to)| to == layers);
        match self {
            GenericWeights::Gguf { .. } | GenericWeights::GgufSplit { .. } => {
                let tensor_bytes = |name: &str| {
                    content
                        .tensor_infos
                        .get(name)
                        .map_or(0, |t| t.size_in_bytes() as u64)
                };
                let block_bytes: u64 = content
                    .tensor_infos
                    .iter()
                    .filter(|(n, _)| n.starts_with("blk.") && in_share(n))
                    .map(|(_, t)| t.size_in_bytes() as u64)
                    .sum();
                // An untied model uploads `output.weight`; a tied one uploads its
                // embedding table as the projection.
                let head_bytes = match tensor_bytes("output.weight") {
                    _ if !holds_head => 0,
                    0 => tensor_bytes("token_embd.weight"),
                    b => b,
                };
                (block_bytes > 0).then_some((block_bytes, head_bytes))
            }
            GenericWeights::Awq { dir, shards } => {
                let st =
                    unsafe { crate::tensor::safetensors::MmapedSafetensors::multi(shards) }.ok()?;
                let cfg = crate::inference::load::awq_loader::parse_config_json(dir).ok()?;
                let (block_bytes, head_bytes) =
                    crate::inference::generic_transformer::text_bytes(&st, &cfg, level)?;
                // The dense reader counts the norms and the like; the packed projections of a
                // quantised block (weights, zero points, scales) are stored under their own
                // names and are most of what the block holds.
                // A checkpoint the dense layouts read has its packed projections counted by
                // the dense reader, in the format they are held in.
                let packed: u64 = st
                    .byte_sizes()
                    .into_iter()
                    .filter(|(name, _)| cfg.quantized && packed_projection_in_block(name))
                    .map(|(_, bytes)| bytes as u64)
                    .sum();
                Some((block_bytes + packed, head_bytes))
            }
        }
    }
}

/// The vocabulary keys of a GGUF file's SentencePiece tokenizer, read from a serialised
/// `tokenizer.model`: the pieces in id order, their scores and types, and the leading space.
pub(crate) fn spm_vocabulary(model: &[u8]) -> Vec<(String, gguf_file::Value)> {
    use gguf_file::Value;
    let spm = crate::inference::token::sentencepiece::model_pieces(model);
    let column =
        |f: &dyn Fn(&(String, f32, i32)) -> Value| Value::Array(spm.pieces.iter().map(f).collect());
    let mut keys = vec![
        (
            "tokenizer.ggml.model".to_string(),
            Value::String("llama".into()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            column(&|p| Value::String(p.0.clone())),
        ),
        (
            "tokenizer.ggml.scores".to_string(),
            column(&|p| Value::F32(p.1)),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            column(&|p| Value::I32(p.2)),
        ),
    ];
    if let Some(prefix) = spm.add_dummy_prefix {
        keys.push((
            "tokenizer.ggml.add_space_prefix".to_string(),
            Value::Bool(prefix),
        ));
    }
    keys
}

/// An AWQ checkpoint described as the header the loading route reads: its config, its
/// tokenizer, its end-of-sequence ids and its declared context, beside the shards that
/// carry the layers.
/// Its projections are listed in the formats they are held in at `level`.
pub(crate) fn awq_checkpoint(
    dir: &str,
    level: crate::inference::engine::llm_engine::Fidelity,
) -> AnyResult<(gguf_file::Content, Vec<String>)> {
    use crate::inference::load::awq_loader as awql;
    let cfg = awql::parse_config_json(dir)?;
    let (_, shards) = awql::checkpoint_shards(std::path::Path::new(dir))?;
    let st = unsafe { crate::tensor::safetensors::MmapedSafetensors::multi(&shards)? };
    let holds = |tail: &str| st.names().iter().any(|n| n.ends_with(tail));
    let present = awql::AwqTensorPresence {
        has_q_bias: holds("layers.0.self_attn.q_proj.bias") || holds("layers.0.attention.wq.bias"),
        has_qk_norm: holds("layers.0.self_attn.q_norm.weight"),
    };
    let mut content = awql::synth_gguf_content(&cfg, present);
    let arch = cfg.gguf_arch.clone();
    let meta = &mut content.metadata;
    // The checkpoint's tokenizer.json, else its tekken.json read into the same form, else its
    // SentencePiece tokenizer.model as the vocabulary keys a GGUF file carries.
    let tokenizer_json = std::path::Path::new(dir).join("tokenizer.json");
    let tekken_json = std::path::Path::new(dir).join(super::tekken::TEKKEN_FILE);
    let spm_model = std::path::Path::new(dir).join("tokenizer.model");
    let spm_only = !tokenizer_json.exists() && !tekken_json.exists() && spm_model.exists();
    let tekken = if spm_only {
        let bytes = std::fs::read(&spm_model)
            .map_err(|e| anyhow!("tokenizer {}: {e}", spm_model.display()))?;
        meta.extend(spm_vocabulary(&bytes));
        None
    } else {
        let (tokenizer, tekken) = if tokenizer_json.exists() || !tekken_json.exists() {
            let json = std::fs::read_to_string(&tokenizer_json)
                .map_err(|e| anyhow!("AWQ tokenizer {}: {e}", tokenizer_json.display()))?;
            (json, None)
        } else {
            let tekken = super::tekken::Tekken::open(&tekken_json)?;
            let json = tekken
                .build()?
                .to_string(false)
                .map_err(|e| anyhow!("AWQ tokenizer {}: {e}", tekken_json.display()))?;
            (json, Some(tekken))
        };
        meta.insert(
            super::gguf::EMBEDDED_TOKENIZER_KEY.to_string(),
            gguf_file::Value::String(tokenizer),
        );
        tekken
    };
    // With no end-of-sequence id declared anywhere, the sampler still honours the
    // tokenizer's own stops.
    let (eos, extra) = awq_eos_tokens(dir)
        .or_else(|| Some((tekken.as_ref()?.eos()?, Vec::new())))
        .unwrap_or((0, Vec::new()));
    meta.insert(
        "tokenizer.ggml.eos_token_id".into(),
        gguf_file::Value::U32(eos),
    );
    let bos = awq_token_id(dir, "bos_token_id").or_else(|| tekken.as_ref()?.bos());
    if let Some(bos) = bos {
        meta.insert(
            "tokenizer.ggml.bos_token_id".into(),
            gguf_file::Value::U32(bos),
        );
    }
    if !extra.is_empty() {
        meta.insert(
            "tokenizer.ggml.eos_token_ids".into(),
            gguf_file::Value::Array(extra.into_iter().map(gguf_file::Value::U32).collect()),
        );
    }
    meta.insert(
        format!("{arch}.context_length"),
        gguf_file::Value::U32(declared_context(std::path::Path::new(dir)) as u32),
    );
    if cfg.vocab_size > 0 {
        meta.insert(
            format!("{arch}.vocab_size"),
            gguf_file::Value::U32(cfg.vocab_size as u32),
        );
    }
    // A dense checkpoint's header lists the tensors the loader will read, so what placement and
    // the cache decide from them (the experts, the sinks, which blocks attend) is the model's.
    if !cfg.quantized {
        let ck = crate::inference::generic_transformer::DenseCheckpoint::open(
            &content, &shards, &cfg, level,
        )
        .map_err(|e| anyhow!(e.to_string()))?;
        content = ck.content;
    }
    Ok((content, shards))
}

pub(super) fn resolve_awq_dir(candidate: &str) -> Option<String> {
    use crate::inference::load::awq_loader::{find_awq_model_dir, find_dense_model_dir};
    // An encoder classifier is a checkpoint its own load reads.
    let is_checkpoint = |dir: &str| {
        find_awq_model_dir(dir)
            .or_else(|| find_dense_model_dir(dir))
            .or_else(|| {
                crate::inference::model::bert::claims_checkpoint_dir(std::path::Path::new(dir))
                    .then(|| dir.to_string())
            })
    };
    if candidate.is_empty() {
        return None;
    }
    if is_checkpoint(candidate).is_some() {
        return Some(candidate.to_string());
    }
    let snaps = format!("{candidate}/snapshots");
    if let Ok(rd) = std::fs::read_dir(&snaps) {
        // Pick the first snapshot whose config.json is AWQ (HF caches usually
        // hold one snapshot per revision).
        let mut dirs: Vec<String> = rd
            .flatten()
            .map(|e| e.path().to_string_lossy().to_string())
            .collect();
        dirs.sort();
        for p in dirs {
            if is_checkpoint(&p).is_some() {
                return Some(p);
            }
        }
    }
    None
}

/// Resolve an HF repo id (`org/name[:tag]`) to an AWQ hub directory by mapping
/// it to the standard HF cache layout `models--org--name/snapshots/<hash>` under
/// each candidate root. Lets a request use the natural model name
/// `Quickpanda/deepcoder-14b-preview-awq` (the validator allows single slashes).
pub(super) fn resolve_awq_repo(model_id: &str, roots: &[PathBuf]) -> Option<String> {
    let base = model_id.split(':').next().unwrap_or(model_id);
    let (org, name) = base.split_once('/')?;
    if org.is_empty() || name.is_empty() || name.contains('/') {
        return None;
    }
    let hub = format!("models--{org}--{name}");
    for root in roots {
        let cand = root.join(&hub);
        if let Some(d) = resolve_awq_dir(&cand.to_string_lossy()) {
            return Some(d);
        }
    }
    None
}

/// A block-scaled checkpoint directory of a Sinkhorn wide residual, loaded through the generic
/// route: placed by the plan and the ladder, served by `GenericBackend`.
///
/// The layers read the shards in place.
/// The routed experts stay views of the shards.
/// The engram layers load when the tokenizer lets their hash layout be derived.
pub(super) fn load_wide_checkpoint(
    dir: &std::path::Path,
    model_id: &str,
    user_context_length: usize,
    quality: QualityLevel,
    kv_quant: KvQuant,
    state_cache: Option<std::sync::Arc<crate::inference::cache::state_disk::StateStore>>,
    generation_defaults: super::generation_defaults::GenerationDefaults,
) -> AnyResult<LoadedModelState> {
    use crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta;
    use crate::inference::generic_transformer::BlockScaledCheckpoint;

    let t0 = std::time::Instant::now();
    let checkpoint =
        BlockScaledCheckpoint::open(dir).map_err(|e| anyhow!("{}: {e}", dir.display()))?;
    let tokenizer_path = dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow!("{}: {e}", tokenizer_path.display()))?;
    let meta = WideSparseMeta::from_reference(&checkpoint.reference, None)
        .map_err(|e| anyhow!("{}: {e}", dir.display()))?;
    let file_size = checkpoint_bytes(dir)?;
    let eos_token_id = super::gguf::sidecar_token_id(&dir.join("config.json"), "eos_token")
        .ok_or_else(|| anyhow!("{}: no eos_token in tokenizer_config.json", dir.display()))?;
    let eos_token_ids_extra =
        checkpoint_end_ids(dir, eos_token_id, &tokenizer, &generation_defaults.stop);
    let context_length = checkpoint_window(dir, user_context_length);
    let mut model = place_wide_checkpoint(
        model_id,
        &checkpoint,
        &meta,
        file_size,
        context_length,
        kv_quant,
    )?;
    if quality != QualityLevel::Exact {
        let ids = crate::inference::generic_transformer::routing_calibration::calibration_ids(
            &tokenizer,
            super::gguf::sidecar_token_id(&dir.join("config.json"), "bos_token"),
        );
        let identity = format!("{}:{file_size}", dir.display());
        if let Some(ids) = ids {
            if let Err(e) =
                crate::inference::generic_transformer::routing_calibration::calibrate_loaded(
                    &mut model, quality, &identity, &ids,
                )
            {
                warn!("quality calibration failed, routing stays exact: {e}");
            }
        }
    }
    let n_layers = model.segment_layers();
    info!(
        "✅ wide-residual checkpoint loaded through the generic route from {} in {:.1}s ({} layers, {} routed experts, engram {})",
        dir.display(),
        t0.elapsed().as_secs_f32(),
        n_layers,
        meta.mixture.routed,
        if meta.ngram.is_some() { "on" } else { "off" },
    );
    let mut backend: BoxedModelBackend = Box::new(
        crate::inference::engine::model_backend::GenericBackend(model),
    );
    // The states of a prompt are stored under the shards and the configuration they were
    // computed with.
    if let Some(store) = state_cache {
        let mut files = crate::inference::cache::state_disk::FilesDigest::new();
        let mut hashed: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|x| x == "safetensors" || x == "json")
            })
            .collect();
        hashed.sort();
        match hashed.iter().try_for_each(|p| files.path(p)) {
            Ok(()) => {
                let identity = crate::inference::cache::state_disk::identity(&[
                    &files.finish(),
                    format!("{kv_quant:?}").as_bytes(),
                ]);
                if backend.attach_state_cache(store, identity) {
                    info!("state cache on for the wide-residual checkpoint");
                }
            }
            Err(e) => warn!("state cache off: {e}"),
        }
    }
    Ok(LoadedModelState {
        name: model_id.to_string(),
        num_layers: n_layers,
        hidden_size: meta.d_model,
        num_heads: meta.heads,
        vocab_size: meta.vocab,
        context_length,
        eos_token_id,
        #[cfg(feature = "gpu")]
        moondream_graph: None,
        moondream_decode_count: 0,
        #[cfg(feature = "gpu")]
        kept_graphs: Default::default(),
        #[cfg(feature = "gpu")]
        draft_graph: Default::default(),
        #[cfg(feature = "gpu")]
        draft_step: Default::default(),
        draft_primed: false,
        draft_mark: None,
        exact_prefill: None,
        eos_token_ids_extra,
        file_size,
        model: backend,
        tokenizer: std::sync::Arc::new(tokenizer),
        device: Device::Cpu,
        image_embeds: None,
        audio: None,
        qwen35_vision: Vec::new(),
        image_embed_cache: super::image_cache::ImageEmbedCache::new(),
        grammar_factory: std::sync::OnceLock::new(),
        pools: false,
        multi_vector: None,
        classifier: None,
        decision_head: None,
        generation_defaults,
    })
}

/// The ids besides `eos` that end a generation of the checkpoint in `dir`: the end-of-sequence
/// ids its generation config lists, then the ends its files declare.
///
/// `stops` are the stop sequences of the model's parameters.
pub(super) fn checkpoint_end_ids(
    dir: &std::path::Path,
    eos: u32,
    tokenizer: &Tokenizer,
    stops: &[String],
) -> Vec<u32> {
    let listed = awq_eos_tokens(&dir.to_string_lossy())
        .map(|(first, rest)| std::iter::once(first).chain(rest).collect())
        .unwrap_or_default();
    let template = crate::api::handlers::path_chat_format(dir).template;
    super::end_tokens::end_ids(eos, listed, None, tokenizer, template.as_deref(), stops)
}

/// Bytes of the safetensors shards of the checkpoint in `dir`.
pub(crate) fn checkpoint_bytes(dir: &std::path::Path) -> AnyResult<u64> {
    let mut shards: Vec<_> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    shards.sort();
    Ok(shards
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum())
}

/// The generic model of the block-scaled checkpoint `checkpoint`, placed by the plan and the
/// ladder for a context of `context_length` tokens.
///
/// `meta` describes the checkpoint.
/// `file_size` is the bytes of its shards.
pub(crate) fn place_wide_checkpoint(
    owner: &str,
    checkpoint: &crate::inference::generic_transformer::BlockScaledCheckpoint,
    meta: &crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta,
    file_size: u64,
    context_length: usize,
    kv_quant: KvQuant,
) -> AnyResult<crate::inference::generic_transformer::GenericHeteroTransformer> {
    use crate::inference::generic_transformer::GenericHeteroTransformer;
    use crate::inference::place::ladder::load_placed;

    let (demand, offer) = wide_checkpoint_placement(owner, meta, file_size, context_length, true);
    load_placed(
        "wide-residual checkpoint",
        &demand,
        &offer.cards,
        || false,
        |plan| {
            GenericHeteroTransformer::from_block_scaled(
                checkpoint,
                plan,
                kv_quant,
                Some(context_length),
            )
        },
    )
    .map_err(|e| anyhow!("Failed to load {}: {e}", checkpoint.dir.display()))
}

/// What the block-scaled checkpoint `meta` describes asks of the cards for a context of
/// `context_length` tokens, and the cards it is offered.
///
/// `file_size` is the bytes of its shards.
/// `reclaim` lets the offer ask the other models on the cards for the memory they keep.
/// The placement preview reads the same demand and the same offer.
pub(crate) fn wide_checkpoint_placement(
    owner: &str,
    meta: &crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta,
    file_size: u64,
    context_length: usize,
    reclaim: bool,
) -> (
    crate::inference::place::ladder::Demand,
    crate::inference::place::llm::Offer,
) {
    let planned_ctx = context_length.min(crate::inference::cache::KV_WORKING_WINDOW_TOKENS);
    let reserve = crate::inference::place::runtime_demand::llm_work_reserve(
        meta.d_model,
        PREFILL_CHUNK_TOKENS,
    );
    let demand =
        crate::inference::place::llm::wide_sparse_demand(meta, file_size, 0, planned_ctx, reserve);
    let offer = if crate::gpu::cards_allowed() {
        crate::inference::place::llm::offer_reading(
            owner,
            None,
            file_size.saturating_add(reserve),
            0,
            reclaim,
        )
    } else {
        crate::inference::place::llm::Offer::default()
    };
    (demand, offer)
}

/// The window a load of the checkpoint in `dir` opens: `user_context_length` when set, else the
/// context the checkpoint declares.
pub(super) fn checkpoint_window(dir: &std::path::Path, user_context_length: usize) -> usize {
    if user_context_length > 0 {
        user_context_length
    } else {
        declared_context(dir)
    }
}

/// The context a checkpoint directory declares (`max_position_embeddings` of its
/// `config.json`), else the working window a cache is built for.
pub(super) fn declared_context(dir: &std::path::Path) -> usize {
    checkpoint_context(dir).unwrap_or(crate::inference::cache::KV_WORKING_WINDOW_TOKENS)
}

/// The context a checkpoint directory's `config.json` declares, `None` when it declares none.
pub(crate) fn checkpoint_context(dir: &std::path::Path) -> Option<usize> {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| {
            crate::inference::load::hf_config::lookup_u(
                &v,
                &[
                    "max_position_embeddings",
                    "max_seq_len",
                    "seq_length",
                    "n_positions",
                ],
            )
        })
}

/// An AWQ checkpoint's generation_config.json, else its config.json.
fn awq_generation_config(dir: &str) -> Option<serde_json::Value> {
    let read = |f: &str| {
        std::fs::read_to_string(format!("{dir}/{f}"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    };
    read("generation_config.json").or_else(|| read("config.json"))
}

/// What `config` declares under `key`, at its top level or in its `text_config`.
/// A checkpoint that wraps a text model in a multimodal one declares its tokens there.
fn declared<'a>(config: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    config
        .get(key)
        .or_else(|| config.get("text_config")?.get(key))
}

/// A scalar token id an AWQ checkpoint's generation config declares under `key`.
fn awq_token_id(dir: &str, key: &str) -> Option<u32> {
    declared(&awq_generation_config(dir)?, key)?
        .as_u64()
        .map(|i| i as u32)
}

/// Read the EOS token id(s) for an AWQ checkpoint from generation_config.json
/// (falling back to config.json). `eos_token_id` may be a scalar or an array.
/// `None` when neither file declares one.
pub(super) fn awq_eos_tokens(dir: &str) -> Option<(u32, Vec<u32>)> {
    let mut ids: Vec<u32> = Vec::new();
    if let Some(v) = awq_generation_config(dir) {
        match declared(&v, "eos_token_id") {
            Some(serde_json::Value::Number(n)) => {
                if let Some(i) = n.as_u64() {
                    ids.push(i as u32);
                }
            }
            Some(serde_json::Value::Array(a)) => {
                for x in a {
                    if let Some(i) = x.as_u64() {
                        ids.push(i as u32);
                    }
                }
            }
            _ => {}
        }
    }
    let (&first, rest) = ids.split_first()?;
    Some((first, rest.to_vec()))
}

/// A vision tower as the load placed it: one that runs beside the text model, or one whose
/// embeddings splice into the text stream.
enum Placed {
    Tower(VisionTower),
    Spliced(crate::inference::model::qwen35::vision::Qwen35Vision),
}

/// `model` with the block draft a companion file of `model_file` declares, in place of the one
/// the model file carried.
///
/// A share of the layers takes none: a block draft reads the layers of every range of the stack.
pub(super) fn with_companion_draft(
    mut model: GenericHeteroTransformer,
    model_file: &std::path::Path,
    layer_share: Option<(usize, usize)>,
) -> GenericHeteroTransformer {
    if layer_share.is_none() {
        model.locate_block_draft(model_file);
    }
    model
}

pub(super) fn try_wrap_with_vision(
    mut text: GenericHeteroTransformer,
    projector_blob: Option<&std::path::Path>,
    keep: u64,
    vocab: &[(&'static str, u32)],
) -> AnyResult<BoxedModelBackend> {
    let Some(blob) = projector_blob else {
        return Ok(Box::new(GenericBackend(text)));
    };
    // The projector's clip.projector_type picks the tower: "pixtral" loads the
    // Pixtral ViT, "mlp" the CLIP tower (which checks the file's vision shapes
    // and leaves the model text-only when they differ). Any other type, or a
    // projector without the key, leaves the model text-only.
    // A directory is a checkpoint carrying the tower; a file is an `mmproj`.
    if crate::inference::model::pixtral::checkpoint_has_tower(blob) {
        return Ok(attach_checkpoint_vision(text, blob, keep));
    }
    #[cfg(feature = "audio")]
    if blob.is_dir() {
        return Ok(attach_audio_tower(text, blob, keep));
    }
    let projector_type = sniff_projector_type(blob).unwrap_or_default();
    #[cfg(feature = "audio")]
    if crate::inference::model_facts::audio_facts(&projector_type).is_some() {
        return Ok(attach_audio_tower(text, blob, keep));
    }
    // A tower whose embeddings splice into the text stream at a vocabulary entry.
    let spliced = crate::inference::model_facts::vision_facts(&projector_type).map(|facts| {
        vocab
            .iter()
            .find(|(placeholder, _)| *placeholder == facts.placeholder)
            .map(|&(_, id)| id)
    });
    if let Some(None) = spliced {
        info!(
            "📷 projector {} splices at a token the vocabulary lacks; text only",
            blob.display()
        );
        return Ok(Box::new(GenericBackend(text)));
    }
    if spliced.is_none() && !matches!(projector_type.as_str(), "pixtral" | "mlp") {
        info!(
            "📷 projector {} has type {:?}, which no tower here loads; text only",
            blob.display(),
            projector_type
        );
        return Ok(Box::new(GenericBackend(text)));
    }
    // The tower runs once per image, so it is offered the cards the text model holds no
    // layer on first, then the text model's cards with `keep` left free for its work and
    // cache. It holds its weights and the staging of loading them.
    let tower = match projector_type.as_str() {
        "pixtral" => "Pixtral",
        "mlp" => "CLIP",
        other => other,
    };
    let bytes = std::fs::metadata(blob).map(|m| m.len()).unwrap_or(0);
    let need = bytes.saturating_add(crate::inference::place::runtime_demand::load_runtime_floor(
        bytes,
    ));
    let hot: Vec<usize> = text.layer_cuda_ordinals().into_iter().collect();
    let cards = crate::inference::place::ladder::aside(
        &crate::inference::place::ladder::cards(0),
        &hot,
        keep,
    );
    let t0 = std::time::Instant::now();
    let placed = crate::inference::place::ladder::load_whole_on(
        &format!("{tower} vision tower"),
        need,
        need,
        &cards,
        None,
        |on| {
            // The towers take a plain card handle, not the placement's stream-bound one.
            let device = match on.location() {
                crate::tensor::DeviceLocation::Cuda { gpu_id } => {
                    crate::tensor::Device::new_cuda(gpu_id)?
                }
                _ => crate::tensor::Device::Cpu,
            };
            info!(
                "📷 Loading {tower} vision tower from {} onto {:?}",
                blob.display(),
                device.location()
            );
            if spliced.is_some() {
                let mut file = std::fs::File::open(blob)?;
                let content = crate::tensor::quantized::gguf_file::read_mapped_file(&file)
                    .map_err(|e| anyhow!("{e}"))?;
                crate::inference::model::qwen35::vision::Qwen35Vision::from_gguf(
                    &content,
                    &mut file,
                    text.hidden_size(),
                    &device,
                )
                .map(Placed::Spliced)
                .map_err(|e| anyhow!("{e}"))
            } else if projector_type == "pixtral" {
                crate::inference::model::pixtral::PixtralVision::load_mmproj(
                    &blob.to_string_lossy(),
                    &device,
                )
                .map(|v| Placed::Tower(VisionTower::Pixtral(v)))
                .map_err(|e| anyhow!("{e}"))
            } else {
                crate::inference::model::moondream::vision::MoondreamVisionEncoder::from_clip_gguf(
                    blob, &device,
                )
                .map(|v| Placed::Tower(VisionTower::Clip(v)))
                .map_err(|e| anyhow!("{e}"))
            }
        },
    );
    match placed {
        Ok((Placed::Tower(vision), _)) => {
            info!("✅ Vision tower loaded in {} ms", t0.elapsed().as_millis());
            Ok(Box::new(GenericVisionBackend { text, vision }))
        }
        Ok((Placed::Spliced(tower), _)) => {
            info!("✅ Vision tower loaded in {} ms", t0.elapsed().as_millis());
            text.attach_spliced_vision(tower, spliced.flatten().unwrap_or_default());
            Ok(Box::new(GenericBackend(text)))
        }
        Err(e) => {
            warn!("⚠️  {tower} vision load failed ({e}); model will work for text only");
            Ok(Box::new(GenericBackend(text)))
        }
    }
}

/// The Pixtral tower of the native checkpoint at `dir`, loaded beside the text model it feeds.
/// The tower runs once per image, so it is offered the cards the text model holds no layer on
/// first, then the text model's cards with `keep` left free. A tower that does not load, or
/// whose rows are not as wide as the text model's, leaves the model text only.
fn attach_checkpoint_vision(
    text: GenericHeteroTransformer,
    dir: &std::path::Path,
    keep: u64,
) -> BoxedModelBackend {
    let bytes = crate::inference::model::pixtral::resident_bytes(dir);
    let need = bytes.saturating_add(crate::inference::place::runtime_demand::load_runtime_floor(
        bytes,
    ));
    let hot: Vec<usize> = text.layer_cuda_ordinals().into_iter().collect();
    let cards = crate::inference::place::ladder::aside(
        &crate::inference::place::ladder::cards(0),
        &hot,
        keep,
    );
    let t0 = std::time::Instant::now();
    let placed = crate::inference::place::ladder::load_whole_on(
        "Pixtral vision tower",
        need,
        need,
        &cards,
        None,
        |on| {
            // The tower takes a plain card handle, not the placement's stream-bound one.
            let device = match on.location() {
                crate::tensor::DeviceLocation::Cuda { gpu_id } => {
                    crate::tensor::Device::new_cuda(gpu_id)?
                }
                _ => crate::tensor::Device::Cpu,
            };
            info!(
                "📷 Loading the Pixtral vision tower from {} onto {:?}",
                dir.display(),
                device.location()
            );
            crate::inference::model::pixtral::PixtralVision::from_checkpoint(dir, &device)
                .map_err(|e| anyhow!("{e}"))
        },
    );
    match placed {
        Ok((vision, _)) if vision.embedding_width() == text.hidden_size() => {
            info!("✅ Vision tower loaded in {} ms", t0.elapsed().as_millis());
            Box::new(GenericVisionBackend {
                text,
                vision: VisionTower::Pixtral(vision),
            })
        }
        Ok((vision, _)) => {
            warn!(
                "⚠️  the vision tower projects to {} and the model is {} wide; text only",
                vision.embedding_width(),
                text.hidden_size()
            );
            Box::new(GenericBackend(text))
        }
        Err(e) => {
            warn!("⚠️  Pixtral vision load failed ({e}); model will work for text only");
            Box::new(GenericBackend(text))
        }
    }
}

/// The speech tower of an `mmproj` GGUF, loaded beside the text model it feeds. The tower
/// runs once per clip, so it is offered the cards the text model holds no layer on first,
/// then the text model's cards with `keep` left free. A tower that does not load leaves the
/// model text only.
#[cfg(feature = "audio")]
fn attach_audio_tower(
    mut text: GenericHeteroTransformer,
    blob: &std::path::Path,
    keep: u64,
) -> BoxedModelBackend {
    use crate::inference::model::audio_in::{resident_bytes, AudioTower};
    let bytes = resident_bytes(blob);
    let need = bytes.saturating_add(crate::inference::place::runtime_demand::load_runtime_floor(
        bytes,
    ));
    let hot: Vec<usize> = text.layer_cuda_ordinals().into_iter().collect();
    let cards = crate::inference::place::ladder::aside(
        &crate::inference::place::ladder::cards(0),
        &hot,
        keep,
    );
    let t0 = std::time::Instant::now();
    let placed = crate::inference::place::ladder::load_whole_on(
        "audio tower",
        need,
        need,
        &cards,
        None,
        |on| {
            let device = match on.location() {
                crate::tensor::DeviceLocation::Cuda { gpu_id } => {
                    crate::tensor::Device::new_cuda(gpu_id)?
                }
                _ => crate::tensor::Device::Cpu,
            };
            info!(
                "Loading the audio tower from {} onto {:?}",
                blob.display(),
                device.location()
            );
            if blob.is_dir() {
                AudioTower::from_checkpoint(blob, &device)
            } else {
                AudioTower::from_mmproj(blob, &device)
            }
            .map_err(|e| anyhow!("{e}"))
        },
    );
    match placed
        .map(|(tower, _)| tower)
        .and_then(|tower| text.set_audio_tower(tower).map_err(|e| anyhow!("{e}")))
    {
        Ok(()) => info!("Audio tower loaded in {} ms", t0.elapsed().as_millis()),
        Err(e) => warn!("audio tower not loaded ({e}); model will work for text only"),
    }
    Box::new(GenericBackend(text))
}

/// Read `clip.projector_type` from an mmproj GGUF (cheap: metadata only).
pub(super) fn sniff_projector_type(path: &std::path::Path) -> Option<String> {
    let content = crate::tensor::quantized::gguf_file::open_header(path).ok()?;
    content
        .metadata
        .iter()
        .find(|(k, _)| *k == "clip.projector_type")
        .and_then(|(_, v)| v.to_string().ok().cloned())
}

/// How many sequences a model that keeps per-sequence state may decode together.
///
/// Each sequence holds the state of `context_length` positions in host memory.
/// `host_budget` is what the host may give to the sequences.
/// `None` when it holds fewer than 2: batching gains nothing over serial decode.
#[cfg(any(feature = "gpu", test))]
pub(super) fn sequence_cap(
    model: &GenericHeteroTransformer,
    context_length: usize,
    host_budget: u64,
) -> Option<usize> {
    let per_sequence = model.sequence_state_bytes(context_length)?.max(1);
    let cap = usize::try_from(host_budget / per_sequence).unwrap_or(usize::MAX);
    (cap >= 2).then_some(cap)
}

/// Try to move a loaded `cb_eligible` GPU `GenericHetero` model into a
/// `ContinuousServer` worker for batched concurrent serving. The card's room is divided by
/// `place::paged` from the model's shape. Returns the model back unchanged on any failure
/// so the caller keeps the serial path.
///
/// A model whose layers keep each sequence's state goes to a worker that owns it, at most
/// `sequence_cap` sequences decoding together.
#[cfg(feature = "gpu")]
pub(super) fn try_spawn_continuous(
    owner: &str,
    model: GenericHeteroTransformer,
    eos: Vec<u32>,
    context_length: usize,
) -> std::result::Result<
    crate::inference::serve::continuous_serve::ContinuousServer,
    GenericHeteroTransformer,
> {
    use crate::inference::place::{paged, runtime_demand};
    use crate::inference::serve::continuous_serve::ContinuousServer;
    // The worker notes its out-of-memory errors under the model's owner.
    let _notes = crate::inference::place::vram_manager::notes_of(owner);
    if model.sequence_mixers().is_ok() {
        let Some(max_sequences) = sequence_cap(
            &model,
            context_length,
            crate::inference::place::layer_executor::host_spill_budget_bytes(),
        ) else {
            warn!("CB serve: the host holds fewer than two sequences of {context_length} tokens - staying serial");
            return Err(model);
        };
        info!("CB serve: ContinuousServer over per-sequence states, max_running {max_sequences}");
        return ContinuousServer::spawn_sequences(
            model,
            eos,
            context_length,
            max_sequences,
            PREFILL_CHUNK_TOKENS,
        )
        .map_err(|(model, e)| {
            warn!("CB serve: spawn failed ({e}) - staying serial");
            model
        });
    }
    // A model that served batched before starts its worker over the pool it kept: the same
    // size, and no new card memory.
    if let Some(pool) = model.take_parked_pool() {
        let (num_blocks, max_running) = pool.size();
        let arc = std::sync::Arc::new(model);
        let started = std::time::Instant::now();
        let spawned = ContinuousServer::spawn_over(std::sync::Arc::clone(&arc), eos, pool);
        info!(
            "CB serve: worker spawned over its kept pool of {num_blocks} blocks, max_running \
             {max_running}, in {:.0} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        return spawned.map_err(|e| {
            warn!("CB serve: spawn failed ({e}) - staying serial");
            std::sync::Arc::try_unwrap(arc)
                .unwrap_or_else(|_| unreachable!("spawn failed yet worker holds the model"))
        });
    }
    let (n_kv, hd, n_layers, _vocab) = model.paged_geometry();
    let block_size = crate::inference::serve::continuous_serve::CB_BLOCK_SIZE;
    // K and V, F16, every layer.
    let block_bytes = (2 * n_kv * hd * 2 * n_layers * block_size) as u64;
    let hidden = model.hidden_size();
    let ffn = model.widest_ffn();
    let shape_for = |chunk: usize| paged::PagedShape {
        block_bytes,
        block_size,
        // A lane is sure of one prompt chunk; longer contexts share the rest of the pool.
        window: context_length.min(PREFILL_CHUNK_TOKENS),
        lane_step_bytes: paged::lane_step_bytes(n_layers, hidden, ffn),
        // The activations of a prompt chunk, and the scores its attention keeps over the
        // keys of the whole context.
        work_reserve: runtime_demand::llm_work_reserve(hidden.max(ffn), chunk)
            .saturating_add(model.prompt_attention_bytes(chunk, context_length)),
    };
    // A lone long prompt reads in the chunk the prefill sizing gives the card before the pool
    // takes its room.
    // The work reserve keeps that chunk's memory beside the pool.
    // A card that then holds fewer than two lanes keeps the reserve of a step's prompt rows.
    let sized =
        crate::inference::engine::model_backend::adaptive_prefill_chunk(model.prefill_shape())
            .max(PREFILL_CHUNK_TOKENS);
    // The pool is sized while no other component loads: a load in progress is taking room
    // that the card still reports free. The next request tries again.
    let Some(_admission) = crate::inference::place::vram_manager::try_load_admission() else {
        warn!("CB serve: another component is loading - staying serial");
        return Err(model);
    };
    // The card's room less what other owners declared, and what other models keep for later
    // requests given back when that holds fewer than two lanes.
    let chunks = [sized, PREFILL_CHUNK_TOKENS];
    let planned = paged::plan_for(owner, &model.compute_device(), &chunks.map(shape_for))
        .map(|(plan, i)| (plan, chunks[i]));
    let Some((plan, prompt_chunk)) = planned else {
        warn!(
            "CB serve: the card holds fewer than two lanes of {} tokens - staying serial",
            context_length.min(PREFILL_CHUNK_TOKENS)
        );
        return Err(model);
    };
    let (num_blocks, max_running) = (plan.blocks, plan.lanes);
    info!(
        "CB serve: ContinuousServer - {num_blocks} blocks x {block_size} = {} KV slots, \
           max_running {max_running}, pool {} MB, prompt chunk {prompt_chunk}",
        num_blocks * block_size,
        (num_blocks as u64 * block_bytes) >> 20
    );
    let arc = std::sync::Arc::new(model);
    let spawn_started = std::time::Instant::now();
    let spawned = ContinuousServer::spawn(
        std::sync::Arc::clone(&arc),
        eos,
        num_blocks,
        block_size,
        max_running,
        // The prompt tokens one step prefills.
        PREFILL_CHUNK_TOKENS,
        // The rows the work reserve was sized for.
        prompt_chunk,
    );
    info!(
        "CB serve: worker spawned in {:.0} ms",
        spawn_started.elapsed().as_secs_f64() * 1e3
    );
    match spawned {
        Ok(s) => Ok(s),
        Err(e) => {
            warn!("CB serve: spawn failed ({e}) - staying serial");
            // spawn drops its model ref on every error path before the worker
            // thread takes ownership, so the original Arc is now unique.
            Err(std::sync::Arc::try_unwrap(arc)
                .unwrap_or_else(|_| unreachable!("spawn failed yet worker holds the model")))
        }
    }
}

/// Moves the served model into its batch worker: a `cb_eligible` GPU `GenericHetero` into a
/// paged `ContinuousServer` (batched decode, with automatic prefix caching). Returns whether the
/// model now serves batched; a model that cannot batch stays as it was.
pub(super) fn promote_to_batched(state: &mut LoadedModelState) -> bool {
    #[cfg(feature = "gpu")]
    {
        if state.model.batched_server().is_some() {
            return true;
        }
        let (eos, ctx) = (state.eos_token_id, state.context_length);
        // The graphs kept between requests are for the serial decode of this model as it stands.
        #[cfg(feature = "gpu")]
        if !state.kept_graphs.is_empty() {
            state.kept_graphs.clear();
            state.model.note_graphs_kept(None);
            state.model.invalidate_graph_state();
        }
        let taken: BoxedModelBackend = std::mem::replace(&mut state.model, Box::new(TakenBackend));
        // Generic dense (Qwen2/3): the paged continuous server, when the GPU is eligible.
        if !taken.cb_eligible_gpu() {
            state.model = taken;
            return false;
        }
        let m = match taken.take_generic() {
            Ok(m) => m,
            Err(other) => {
                state.model = other;
                return false;
            }
        };
        let mut ends = state.eos_token_ids_extra.clone();
        ends.push(eos);
        let format = m.running_format();
        let spawned = try_spawn_continuous(&state.name, m, ends, ctx);
        let (model, batched): (BoxedModelBackend, bool) = match spawned {
            Ok(s) => (
                Box::new(ContinuousBackend(std::sync::Arc::new(s), format)),
                true,
            ),
            Err(m) => (Box::new(GenericBackend(m)), false),
        };
        state.model = model;
        batched
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = state;
        false
    }
}

/// Takes a model served by a paged `ContinuousServer` back to serial serving, once no
/// stream still holds the server. Returns whether the model now serves serially.
pub(super) fn demote_to_serial(state: &mut LoadedModelState) -> bool {
    #[cfg(feature = "gpu")]
    {
        if state.model.batched_server().is_none() {
            return true;
        }
        // The graphs kept between requests are for the serial decode of this model as it stands.
        #[cfg(feature = "gpu")]
        if !state.kept_graphs.is_empty() {
            state.kept_graphs.clear();
            state.model.note_graphs_kept(None);
            state.model.invalidate_graph_state();
        }
        let taken: BoxedModelBackend = std::mem::replace(&mut state.model, Box::new(TakenBackend));
        match taken.into_serial() {
            Ok(serial) => {
                state.model = serial;
                true
            }
            Err(back) => {
                state.model = back;
                false
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = state;
        true
    }
}

#[cfg(feature = "gpu")]
unsafe impl Send for MoondreamGraphState {}
#[cfg(feature = "gpu")]
unsafe impl Sync for MoondreamGraphState {}

/// Full state when a model is loaded
/// CUDA graph capture state for QuantizedMoondream.
/// Captured once after warmup; replayed each decode token to collapse
/// per-launch overhead from ~720 launches/token down to 1 graph launch.
/// Falls back to plain forward on any replay failure (cleared on
/// failure; recaptured on next eligible warmup).
#[cfg(feature = "gpu")]
pub(super) struct MoondreamGraphState {
    pub(super) graph: crate::tensor::cuda_ext::CapturedGraph,
}

pub(crate) struct LoadedModelState {
    pub(super) name: String,
    pub(super) num_layers: usize,
    pub(super) hidden_size: usize,
    pub(super) num_heads: usize,
    pub(super) vocab_size: usize,
    pub(super) context_length: usize,
    pub(super) eos_token_id: u32,
    /// Lazily captured CUDA graph for QuantizedMoondream decode (Step 5).
    #[cfg(feature = "gpu")]
    pub(super) moondream_graph: Option<MoondreamGraphState>,
    /// Decode tokens seen since model load. Drives moondream graph
    /// capture warmup gating (capture fires once after N warmup tokens).
    pub(super) moondream_decode_count: u32,
    /// The decode's recorded graphs, kept between requests while nothing they read has moved.
    #[cfg(feature = "gpu")]
    pub(super) kept_graphs: super::decode::KeptGraphs<super::decode::DecodeGraphs>,
    /// A drafter's recorded step and the logits buffer its replays write, kept between
    /// requests while nothing it reads has moved.
    #[cfg(feature = "gpu")]
    pub(super) draft_graph: super::decode::KeptGraphs<super::decode::DraftGraph>,
    /// How a drafter's next draft token runs in the request under way.
    #[cfg(feature = "gpu")]
    pub(super) draft_step: super::DraftStep,
    /// A drafter step primed or recorded the drafter's step since the decode last asked.
    pub(super) draft_primed: bool,
    /// A recurrent drafter's state before the draft under way, to cut it back to the tokens
    /// the target keeps.
    pub(super) draft_mark: Option<super::draft_mark::DraftMark>,
    /// The prompt of the last text prefill and the logits it ended on, valid while the resident
    /// KV still holds that prompt's rows. Any request that touches the KV another way clears it.
    pub(super) exact_prefill: Option<(Vec<u32>, Tensor)>,
    /// Additional EOS-equivalent token IDs (e.g. Gemma4's
    /// `tokenizer.ggml.eos_token_ids` = [1, 106, 50] where 106 and 50
    /// are turn-end markers used in the chat template). Single
    /// `eos_token_id` is the primary one; this set captures all that
    /// should also terminate generation.
    pub(super) eos_token_ids_extra: Vec<u32>,
    pub(super) file_size: u64,
    pub(super) model: BoxedModelBackend,
    /// Shared, so a request takes a handle rather than a copy of the vocabulary.
    pub(super) tokenizer: std::sync::Arc<Tokenizer>,
    pub(super) device: Device,
    /// Pre-encoded image embeddings for the current request (vision models only)
    pub(super) image_embeds: Option<Tensor>,
    /// The clip of the current request, encoded (speech models only).
    pub(super) audio: Option<AudioClip>,
    /// qwen35moe (Qwen3-VL) vision items of the current request, in the order of their
    /// sentinels in the prompt: an image, or one temporal patch of a clip, each as
    /// `(pixel_values [n_patches, patch_dim], patch grid (gh, gw))`. Unlike moondream
    /// (pre-encoded + prepended), qwen35 keeps the raw patches and runs the ViT + splice at
    /// prefill. Empty = no image.
    pub(super) qwen35_vision: Vec<(Tensor, (usize, usize))>,
    /// One-slot cache for the most-recent vision encode: (image_hash,
    /// projector_output). Same-image requests (bench, chat with shared
    /// image, multi-turn captioning) skip the CLIP forward and reuse the
    /// stored projector output - matches Ollama's prompt-cache semantics
    /// for vision. Single-entry to keep memory bounded; a bigger LRU
    /// could ship later if the use case shows up.
    pub(super) image_embed_cache: super::image_cache::ImageEmbedCache,
    /// Lazily-built llguidance parser factory. Constructed on first
    /// grammar-constrained request from the live tokenizer; cached for reuse
    /// across requests on the same loaded model.
    pub(super) grammar_factory: std::sync::OnceLock<std::sync::Arc<llguidance::ParserFactory>>,
    /// Whether the loaded GGUF declares `{architecture}.pooling_type`: the model is an
    /// embedding model.
    pub(super) pools: bool,
    /// The multi-vector head of the checkpoint: the model gives one vector per token and
    /// scores by late interaction.
    pub(super) multi_vector:
        Option<std::sync::Arc<crate::inference::model::embedding::multi_vector::MultiVector>>,
    /// The classification head the checkpoint holds after its final norm.
    pub(super) classifier:
        Option<std::sync::Arc<crate::inference::model::reranker::head::ClassifierHead>>,
    /// The decision head the checkpoint carries, which answers the decision route.
    pub(super) decision_head: Option<std::sync::Arc<super::decide_head::DecisionHead>>,
    /// The sampling the model recommends, applied to every knob a request leaves unset.
    pub(super) generation_defaults: super::generation_defaults::GenerationDefaults,
}

/// A request's clip as the model reads it: the embeddings that replace the prompt's
/// placeholder, and a hash of the clip that keeps the prompt cache from matching across clips.
/// A request that sends its prompt as embeddings holds them here too, standing for the whole
/// prompt.
pub(super) struct AudioClip {
    pub embeds: Tensor,
    pub hash: u64,
    /// Whether the embeddings are the whole prompt rather than a placeholder's replacement.
    pub whole_prompt: bool,
}

/// Snapshot of one session's cached conversation state. The KV cache itself
/// lives inside `LoadedModelState.model` (a single shared cache) - this
/// struct only records which token sequence the cache currently contains, so
/// the next request can find a common prefix and skip redundant prefill.
#[derive(Clone)]
pub(crate) struct SessionState {
    /// Full token sequence currently represented in the KV cache
    /// (prompt + generated). For vision sessions, this records ONLY the
    /// post-image text tokens (the image embeds occupy positions
    /// [0, image_prefix_len) but aren't in the token stream).
    pub(super) tokens: Vec<u32>,
    /// Model name that owned the cache. If the engine swaps models the
    /// cache is invalidated.
    pub(super) model_name: String,
    /// Hash of the image whose embeddings are in cache positions
    /// [0, image_prefix_len). None for text-only sessions. Set by the
    /// vision prefill path to enable cross-call prefix-KV reuse when the
    /// same image is sent again.
    pub(super) image_hash: Option<u64>,
    /// Number of cache positions occupied by the image prefix
    /// (typically 1 BOS + 729 image embeds = 730 for moondream).
    /// Tokens in `tokens` are at positions [image_prefix_len, ...).
    pub(super) image_prefix_len: usize,
    /// KV rows the cache ACTUALLY holds.
    ///
    /// NOT `tokens.len()`, which is what every reuse decision used to assume. A
    /// sampled token is recorded the moment it is produced but only written to the
    /// cache when it is FORWARDED, so the last one of a generation is always named by
    /// `tokens` and absent from the KV; a rejected speculative draft trims rows the
    /// list still names, widening the gap further. Reusing a prefix longer than the
    /// cache holds builds the attention mask for positions that do not exist, and the
    /// next request dies on the shape - `cannot broadcast [191, 620] to
    /// [1, 16, 191, 617]`, the two lengths in plain sight.
    pub(super) kv_len: usize,
    /// The caller whose prompt this entry holds. No other caller reuses it.
    pub(super) scope: crate::inference::engine::cache_scope::CacheScope,
}

impl SessionState {
    /// Whether this entry may serve a request for `model_name` made by `scope`.
    pub(super) fn belongs_to(
        &self,
        model_name: &str,
        scope: crate::inference::engine::cache_scope::CacheScope,
    ) -> bool {
        self.model_name == model_name && self.scope == scope
    }
}

/// Longest prefix of `prompt` the resident cache can actually serve.
///
/// Two things must agree and did not: the token list names what was PRODUCED, `kv_len`
/// counts what was WRITTEN. Taking the common prefix of the lists alone yields a start
/// position past the end of the cache, and the mask built for it names columns the
/// attention tensor does not have.
/// How many leading tokens of `prompt_tokens` the resident KV can be reused for.
///
/// ONE implementation, called by both the streaming and non-streaming paths. They each
/// carried a copy of a four-branch version of this and the copies had drifted: the
/// streaming one returned 0 without trimming when there was nothing to reuse, leaving the
/// previous request's KV in place while the new prompt prefilled from position 0.
///
/// The rule, stated once: cut the KV to exactly what is being reused, and always leave at
/// least one token for the forward to run on. Every case follows - no entry gives 0, a
/// full match gives len-1, a partial or extending match gives the shared prefix.
/// The reuse offset the cache can actually honour, having been asked.
///
/// The offset above it comes from a table describing the resident KV. The two can
/// disagree: a trim that failed, a cache reset nothing wrote down, a request that trimmed
/// and never finished. Prefilling at an offset the cache does not hold builds the
/// attention mask for a context that is not there - the forward dies on a shape mismatch,
/// or, when the gap is small enough to broadcast, the model reads rows belonging to
/// another prompt and answers with text that is almost right.
///
/// Short means the cache is a shorter prefix of the same tokens, which is sound to
/// continue from. Long means the trim did not take, so the rows past the offset belong to
/// a prompt this one does not share, and the only safe answer is to start cold. A backend
/// that does not report a length is left alone.
pub(crate) fn honest_reuse_start(
    model: &mut dyn crate::inference::engine::model_backend::ModelBackend,
    want: usize,
    prompt: &[u32],
) -> usize {
    match reuse_verdict(model.kv_len(), want) {
        Reuse::AsAsked(n) => n,
        Reuse::Shorten(n) => {
            tracing::warn!(
                "prefix reuse offset {want} is past what the cache holds ({n}); \
                 prefilling from there instead"
            );
            n
        }
        Reuse::Cold(held) => {
            // A model that cannot cut its cache back is never trimmed before this point.
            // It starts cold here as its reuse decided, without a warning.
            // It keeps the rows a state kept for the prompt left in the cache.
            if model.capabilities().trim_kv {
                tracing::warn!(
                    "cache still holds {held} rows after a trim to {want}; starting cold \
                     rather than reading rows this prompt does not share"
                );
                model.reset_kv_from(0);
            } else {
                model.reset_kv_for(prompt);
            }
            0
        }
    }
}

/// The logits of a prompt the resident KV holds whole, when the same prompt comes back.
///
/// The rows of the prompt are the ones its own prefill wrote and the logits are the ones that
/// prefill ended on, so the request resumes exactly where a cold run would, with no forward
/// pass. The KV is cut back to the prompt, dropping the rows the answer added. `None` when the
/// prompt differs, the resident sequence is another one, or the model cannot cut its KV back;
/// the record is dropped then, since the request is about to rewrite the KV.
pub(crate) fn exact_repeat(
    state: &mut LoadedModelState,
    sessions: &std::sync::Arc<tokio::sync::Mutex<std::collections::HashMap<String, SessionState>>>,
    prompt_tokens: &[u32],
    scope: crate::inference::engine::cache_scope::CacheScope,
) -> Option<Tensor> {
    let n = prompt_tokens.len();
    let hit = n > 1
        && state.model.capabilities().trim_kv
        && state
            .exact_prefill
            .as_ref()
            .is_some_and(|(tokens, _)| tokens == prompt_tokens)
        && state.model.kv_len().is_some_and(|held| held >= n)
        && sessions
            .blocking_lock()
            .get(GLOBAL_PROMPT_CACHE_KEY)
            .is_some_and(|s| {
                s.belongs_to(&state.name, scope)
                    && s.image_hash.is_none()
                    && s.kv_len >= n
                    && s.tokens.starts_with(prompt_tokens)
            });
    if hit {
        state.model.trim_kv(n);
        if state.model.kv_len() == Some(n) {
            if let Some(s) = sessions.blocking_lock().get_mut(GLOBAL_PROMPT_CACHE_KEY) {
                s.tokens.truncate(n);
                s.kv_len = n;
            }
            return state.exact_prefill.as_ref().map(|(_, l)| l.clone());
        }
    }
    state.exact_prefill = None;
    None
}

/// What to do about an offset and the cache that is supposed to honour it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Reuse {
    AsAsked(usize),
    Shorten(usize),
    Cold(usize),
}

pub(crate) fn reuse_verdict(held: Option<usize>, want: usize) -> Reuse {
    match held {
        None => Reuse::AsAsked(want),
        Some(held) if held == want => Reuse::AsAsked(want),
        Some(held) if held < want => Reuse::Shorten(held),
        Some(held) => Reuse::Cold(held),
    }
}

pub(crate) fn kv_reuse_start(
    model: &mut dyn crate::inference::engine::model_backend::ModelBackend,
    sessions: &std::sync::Arc<tokio::sync::Mutex<std::collections::HashMap<String, SessionState>>>,
    model_name: &str,
    prompt_tokens: &[u32],
    disabled: bool,
    disk: Option<&crate::inference::cache::kv_disk::KvDiskStore>,
    turn_marker: &dyn Fn(u32) -> bool,
    shift: bool,
    scope: crate::inference::engine::cache_scope::CacheScope,
) -> usize {
    model.set_cache_scope(scope);
    let mut reuse = if disabled || !model.capabilities().trim_kv {
        None
    } else {
        let g = sessions.blocking_lock();
        match g.get(GLOBAL_PROMPT_CACHE_KEY) {
            Some(s) if s.belongs_to(model_name, scope) && s.image_hash.is_none() => {
                Some(reusable_prefix(&s.tokens, prompt_tokens, s.kv_len))
            }
            _ => None,
        }
    };
    // Reuse is only sound on a cold-run chunk boundary. A cold run prefills in fixed
    // chunks from position 0; a warm run re-prefills the tail from `keep`. Off a boundary
    // the tail runs GEMM shapes a cold run never used at those positions, and the
    // reassociated arithmetic flips greedy argmax wherever the top two candidates are
    // close. Rounding down makes the warm tail exactly cold's tail chunks - a fixed
    // remainder was measured insufficient, since any shape difference reassociates.
    // The chunk the model's own prefill runs at, from the same sizing.
    let chunk =
        crate::inference::engine::model_backend::adaptive_prefill_chunk(model.prefill_shape());
    // The next turn of a conversation shares the rows up to its last turn marker: those are
    // kept as they stand, the answer and the new turn are the only tokens read.
    let kept_of = |common: usize| turn_keep(common, prompt_tokens, chunk, turn_marker);
    // A snapshot of another conversation that shares more of this prompt than the
    // resident KV does becomes the resident: the resident sequence itself was copied
    // aside when its request ended, so nothing is lost by the swap.
    if !disabled && model.capabilities().trim_kv {
        let cur_keep = reuse.map(kept_of).unwrap_or(0);
        if let Some((index, snap_common)) = model.best_kv_snapshot(prompt_tokens) {
            if kept_of(snap_common) > cur_keep {
                match model.restore_kv_snapshot(index) {
                    Ok((tokens, kv_len)) => {
                        let mut g = sessions.blocking_lock();
                        g.insert(
                            GLOBAL_PROMPT_CACHE_KEY.to_string(),
                            SessionState {
                                tokens,
                                model_name: model_name.to_string(),
                                image_hash: None,
                                image_prefix_len: 0,
                                kv_len,
                                scope,
                            },
                        );
                        tracing::info!(
                            "kv snapshot restored: {snap_common} tokens shared with the prompt, {kv_len} resident"
                        );
                        reuse = Some(snap_common);
                    }
                    Err(e) => tracing::warn!("kv snapshot restore failed: {e}; resident KV kept"),
                }
            }
        }
    }
    // Then the disk: a sequence written after an earlier request, or an earlier run,
    // that covers more of the prompt than anything in memory. Its blocks come back as
    // a snapshot, which is restored like the others.
    if let (Some(store), false) = (disk, disabled) {
        if let Some((n_layers, _, _)) = model.kv_layout() {
            let cur_keep = reuse.map(kept_of).unwrap_or(0);
            let layout = kv_layout_id(model) ^ scope.folded();
            if let Some((mi, covered)) = store.best(model_name, layout, prompt_tokens) {
                // A windowed manifest's side blob describes one exact prefix length; reuse
                // it only when the whole prefix matches, never a shorter shared run.
                let windowed_ok =
                    !store.manifest_windowed(mi) || covered == store.manifest_covered(mi);
                if windowed_ok && kept_of(covered) > cur_keep {
                    let blocks = covered / store.block_tokens();
                    let loaded = store
                        .load(mi, blocks, n_layers)
                        .map_err(|e| crate::tensor::Error::msg(e.to_string()))
                        .and_then(|rows| {
                            let dt = store.manifest_kv_dtype(mi);
                            model.import_kv_snapshot(
                                prompt_tokens[..covered].to_vec(),
                                covered,
                                rows,
                                dt,
                            )
                        })
                        .and_then(|()| {
                            let (index, _) =
                                model.best_kv_snapshot(prompt_tokens).ok_or_else(|| {
                                    crate::tensor::Error::msg(
                                        "kv disk: imported snapshot not found".to_string(),
                                    )
                                })?;
                            model.restore_kv_snapshot(index)
                        });
                    match loaded {
                        Ok((tokens, kv_len)) => {
                            let mut g = sessions.blocking_lock();
                            g.insert(
                                GLOBAL_PROMPT_CACHE_KEY.to_string(),
                                SessionState {
                                    tokens,
                                    model_name: model_name.to_string(),
                                    image_hash: None,
                                    image_prefix_len: 0,
                                    kv_len,
                                    scope,
                                },
                            );
                            tracing::info!(
                                "kv disk: {covered} tokens of the prompt restored from disk"
                            );
                            reuse = Some(covered);
                        }
                        Err(e) => tracing::warn!("kv disk restore failed: {e}; resident KV kept"),
                    }
                }
            }
        }
    }
    // A prompt clamped to the window keeps its first token and its tail; once a
    // conversation outgrows the window the common prefix with the resident sequence
    // is that first token alone, and every turn re-prefills the whole window. The tail
    // is still resident, at positions `discard` further on: shift it down and prefill
    // only what is new. The shifted keys are re-phased, not recomputed, so the result
    // is not the cold run's bit for bit; `shift` says the caller accepts that, and
    // with it the chunk grid below: a shifted tail is kept whole, since rounding it to
    // a grid that can exceed the window would keep nothing.
    let mut shifted: Option<usize> = None;
    if shift && model.capabilities().shift_kv && reuse.is_some_and(|c| c < chunk) {
        let mut g = sessions.blocking_lock();
        if let Some(s) = g.get_mut(GLOBAL_PROMPT_CACHE_KEY) {
            if let Some((discard, reused)) = shift_reuse_plan(
                &s.tokens,
                prompt_tokens,
                s.kv_len,
                SHIFT_KEEP,
                SHIFT_PROBE,
                SHIFT_PROBE,
            ) {
                match model.shift_kv_tail(SHIFT_KEEP + discard, discard) {
                    Ok(()) => {
                        s.tokens.drain(SHIFT_KEEP..SHIFT_KEEP + discard);
                        s.kv_len = s.kv_len.saturating_sub(discard);
                        tracing::info!(
                            "context shift: dropped {discard} tokens after the first {SHIFT_KEEP}, {reused} reused"
                        );
                        shifted = Some(SHIFT_KEEP + reused);
                    }
                    Err(e) => {
                        tracing::warn!("context shift refused: {e}; cold prefill");
                        model.trim_kv(0);
                        s.tokens.clear();
                        s.kv_len = 0;
                        reuse = None;
                    }
                }
            }
        }
    }
    let keep = match shifted {
        Some(kept) => kept.min(prompt_tokens.len().saturating_sub(1)),
        None => reuse.map(kept_of).unwrap_or(0),
    };
    if model.capabilities().trim_kv {
        model.trim_kv(keep);
    }
    keep
}

/// What identifies a KV layout on disk: the row geometry. Two builds of one model with
/// the same geometry read each other's blocks; a different quantisation of the weights
/// changes the values, not the layout, and the model name keeps those apart.
pub(crate) fn kv_layout_id(
    model: &dyn crate::inference::engine::model_backend::ModelBackend,
) -> u64 {
    match model.kv_layout() {
        Some((layers, n_kv, hd)) => ((layers as u64) << 40) | ((n_kv as u64) << 20) | hd as u64,
        None => 0,
    }
}

/// Writes the snapshot just taken for `tokens` to the disk tier, block by block.
/// Writes the snapshot that holds `tokens` to the disk tier, off the request path. A
/// thread takes the model lock once, copies out only the blocks not yet on disk, most
/// turns one, and writes with the lock released; a response never waits on the copies or
/// the writes, and requests wait at most that one copy.
pub(crate) fn spawn_persist(
    model_state: std::sync::Arc<tokio::sync::Mutex<Option<LoadedModelState>>>,
    store: std::sync::Arc<crate::inference::cache::kv_disk::KvDiskStore>,
    tokens: Vec<u32>,
    scope: crate::inference::engine::cache_scope::CacheScope,
) {
    let spawned = std::thread::Builder::new()
        .name("kv-disk-persist".to_string())
        .spawn(move || persist_kv_snapshot(&model_state, &store, &tokens, scope));
    if let Err(e) = spawned {
        tracing::warn!("kv disk persist thread: {e}");
    }
}

/// Finds the snapshot holding `tokens` whole: its index and resident length.
fn snapshot_index_for(
    model: &dyn crate::inference::engine::model_backend::ModelBackend,
    tokens: &[u32],
) -> Option<(usize, usize)> {
    let (index, common) = model.best_kv_snapshot(tokens)?;
    let (_, kv_len) = model.kv_snapshot_ref(index)?;
    if common < kv_len.min(tokens.len()) {
        return None; // the table holds another sequence; nothing of this one to write
    }
    Some((index, kv_len))
}

fn persist_kv_snapshot(
    model_state: &tokio::sync::Mutex<Option<LoadedModelState>>,
    store: &crate::inference::cache::kv_disk::KvDiskStore,
    tokens: &[u32],
    scope: crate::inference::engine::cache_scope::CacheScope,
) {
    // Under the lock: the snapshot's facts and the rows of the blocks still to write.
    let (model_name, layout, kv_len, kv_dtype, window, staged) = {
        let mut g = model_state.blocking_lock();
        let Some(state) = g.as_mut() else { return };
        state.model.set_cache_scope(scope);
        let model = state.model.as_ref();
        let Some((index, kv_len)) = snapshot_index_for(model, tokens) else {
            return;
        };
        let covered = store.covered_len(tokens.len(), kv_len);
        let layout = kv_layout_id(model) ^ scope.folded();
        let window = match model.export_window_rows(index, covered) {
            Ok(w) => w,
            Err(e) => {
                tracing::warn!("kv disk: window rows export failed: {e}; not persisted");
                return;
            }
        };
        let mut staged = std::collections::HashMap::new();
        for (b, from, to) in store.missing_blocks(&state.name, layout, tokens, covered) {
            match model.export_kv_rows(index, from, to) {
                Ok(rows) => {
                    staged.insert(b, rows);
                }
                Err(e) => {
                    tracing::warn!("kv disk: block export failed: {e}; not persisted");
                    return;
                }
            }
        }
        (
            state.name.clone(),
            layout,
            kv_len,
            model.kv_snapshot_dtype(index).unwrap_or(0),
            window,
            staged,
        )
    };
    // Lock released: the writes.
    let mut staged = staged;
    let result = store.persist(
        &model_name,
        layout,
        tokens,
        kv_len,
        kv_dtype,
        &window,
        |from, _to| {
            staged
                .remove(&(from / store.block_tokens()))
                .ok_or_else(|| anyhow::anyhow!("kv disk: block at {from} was not staged"))
        },
    );
    if let Err(e) = result {
        tracing::warn!("kv disk persist failed: {e}");
    }
}

const SHIFT_KEEP: usize = 1;
/// Tokens compared to locate the prompt's tail in the resident sequence before the
/// match is extended; long enough that chat text does not repeat it by chance.
const SHIFT_PROBE: usize = 64;

/// Where a clamped prompt's tail sits in the resident sequence: `(discard, reused)` such
/// that `cached[n_keep + discard..][..reused] == prompt[n_keep..][..reused]`, found by
/// matching a `probe`-token window then extending it. `None` when the heads differ, the
/// window occurs nowhere after the head, or the match is shorter than `min_reuse`.
pub(crate) fn shift_reuse_plan(
    cached: &[u32],
    prompt: &[u32],
    kv_len: usize,
    n_keep: usize,
    probe: usize,
    min_reuse: usize,
) -> Option<(usize, usize)> {
    let cached = &cached[..kv_len.min(cached.len())];
    if cached.len() <= n_keep || prompt.len() <= n_keep || cached[..n_keep] != prompt[..n_keep] {
        return None;
    }
    let head = &prompt[n_keep..];
    let body = &cached[n_keep..];
    let probe = probe.min(head.len());
    if probe == 0 || body.len() < probe + 1 {
        return None;
    }
    for discard in 1..=body.len() - probe {
        if body[discard..discard + probe] == head[..probe] {
            let reused = body[discard..]
                .iter()
                .zip(head)
                .take_while(|(a, b)| a == b)
                .count();
            return (reused >= min_reuse).then_some((discard, reused));
        }
    }
    None
}

/// The largest reusable prefix that sits on a cold-run chunk boundary, always leaving at
/// least the final token to re-prefill so the call produces logits.
/// Tokens of an encoded prompt to keep a conversation's state at, for the next turn: the ones that
/// lie wholly within its first `bytes` bytes, cut back to the last token the tokenizer never
/// merges with its neighbours (an added token such as a turn marker), since the text after
/// the cut is read again and may tokenise its first characters otherwise. `None` when the tokens
/// are not the encoding's own (the prompt was clamped or given a prefix), or when the cut leaves
/// nothing.
pub(crate) fn stable_prefix_tokens(
    tokenizer: &tokenizers::Tokenizer,
    encoding: &tokenizers::Encoding,
    bytes: usize,
    prompt_len: usize,
) -> Option<usize> {
    if prompt_len != encoding.len() {
        return None;
    }
    let inside = encoding
        .get_offsets()
        .iter()
        .take_while(|(_, end)| *end <= bytes)
        .count();
    let added = tokenizer.get_added_tokens_decoder();
    let ids = encoding.get_ids();
    let cut = (1..=inside)
        .rev()
        .find(|&k| added.contains_key(&ids[k - 1]))
        .unwrap_or(inside.saturating_sub(1));
    (cut > 0).then_some(cut)
}

/// The rows of a shared prefix of `common` tokens that the next request keeps. A prompt that
/// goes on after a turn marker keeps the rows up to the last marker the prefix holds, whatever
/// their number: the tokens of the answer and of the new turn are read, and nothing before them.
/// Where the prefix holds no marker, or the chunk grid keeps more, the rows are the ones a cold
/// prefill's chunks would have produced.
pub(crate) fn turn_keep(
    common: usize,
    prompt: &[u32],
    chunk: usize,
    turn_marker: &dyn Fn(u32) -> bool,
) -> usize {
    let capped = common.min(prompt.len().saturating_sub(1));
    let at_marker = (1..=capped)
        .rev()
        .find(|&i| turn_marker(prompt[i]))
        .unwrap_or(0);
    at_marker.max(chunk_aligned_keep(common, prompt.len(), chunk))
}

pub(crate) fn chunk_aligned_keep(common: usize, prompt_len: usize, chunk: usize) -> usize {
    let capped = common.min(prompt_len.saturating_sub(1));
    capped - capped % chunk.max(1)
}

pub(crate) fn reusable_prefix(cached: &[u32], prompt: &[u32], kv_len: usize) -> usize {
    cached
        .iter()
        .zip(prompt.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(kv_len)
}

#[cfg(test)]
mod declared_token_tests {
    use super::declared;

    /// A token id at the top level of a configuration is read there.
    #[test]
    fn a_top_level_token_is_read_there() {
        let c = serde_json::json!({"eos_token_id": 7, "text_config": {"eos_token_id": 9}});
        assert_eq!(
            declared(&c, "eos_token_id").and_then(|v| v.as_u64()),
            Some(7)
        );
    }

    /// A multimodal configuration declares the text model's tokens in its `text_config`.
    #[test]
    fn a_wrapped_text_model_declares_its_tokens_in_its_text_config() {
        let c = serde_json::json!({"image_token_id": 5, "text_config": {"eos_token_id": 9}});
        assert_eq!(
            declared(&c, "eos_token_id").and_then(|v| v.as_u64()),
            Some(9)
        );
        assert!(declared(&c, "bos_token_id").is_none());
    }
}

#[cfg(test)]
mod prompt_cache_reuse_tests {
    use super::shift_reuse_plan;

    #[test]
    fn shift_plan_finds_the_tail_of_a_grown_conversation() {
        // Resident: BOS then 1..=100. The next turn was clamped to BOS + the last 60
        // of the old window + 10 new tokens: 40 tokens fell out after the head.
        let cached: Vec<u32> = std::iter::once(0).chain(1..=100).collect();
        let prompt: Vec<u32> = std::iter::once(0).chain(41..=110).collect();
        assert_eq!(
            shift_reuse_plan(&cached, &prompt, cached.len(), 1, 8, 16),
            Some((40, 60))
        );
    }

    #[test]
    fn shift_plan_refuses_a_different_head_or_an_absent_tail() {
        let cached: Vec<u32> = std::iter::once(0).chain(1..=100).collect();
        let other_head: Vec<u32> = std::iter::once(7).chain(41..=110).collect();
        assert_eq!(
            shift_reuse_plan(&cached, &other_head, cached.len(), 1, 8, 16),
            None
        );
        let elsewhere: Vec<u32> = std::iter::once(0).chain(500..=560).collect();
        assert_eq!(
            shift_reuse_plan(&cached, &elsewhere, cached.len(), 1, 8, 16),
            None
        );
    }

    #[test]
    fn shift_plan_wants_a_match_worth_a_chunk_and_honours_kv_len() {
        let cached: Vec<u32> = std::iter::once(0).chain(1..=100).collect();
        let short: Vec<u32> = std::iter::once(0)
            .chain(91..=100)
            .chain(200..=230)
            .collect();
        assert_eq!(
            shift_reuse_plan(&cached, &short, cached.len(), 1, 8, 16),
            None
        );
        // Only 50 tokens are in the KV: the match cannot extend past them.
        let prompt: Vec<u32> = std::iter::once(0).chain(21..=110).collect();
        assert_eq!(
            shift_reuse_plan(&cached, &prompt, 51, 1, 8, 16),
            Some((20, 30))
        );
    }

    use super::{chunk_aligned_keep, reusable_prefix, turn_keep};

    /// A conversation's next turn keeps everything up to its last turn marker: the answer and
    /// the new turn are the only tokens read, however short the conversation.
    #[test]
    fn the_next_turn_keeps_the_rows_up_to_its_last_marker() {
        // 10 is the turn marker. The new prompt repeats 14 tokens of the old one, then differs.
        let prompt: Vec<u32> = vec![1, 2, 3, 10, 4, 5, 6, 7, 10, 8, 9, 3, 3, 3, 40, 41, 10, 50];
        let marker = |t: u32| t == 10;
        // The prefix holds markers at 3 and 8: the rows before the last one are kept.
        assert_eq!(turn_keep(14, &prompt, 2048, &marker), 8);
        // A marker past the shared prefix is not a place the rows are known to be right.
        assert_eq!(turn_keep(7, &prompt, 2048, &marker), 3);
        // No marker in the prefix: the cold chunk grid decides, and below a chunk nothing is kept.
        assert_eq!(turn_keep(2, &prompt, 2048, &marker), 0);
        // A grid that keeps more than the marker wins.
        let long: Vec<u32> = (0..5000).map(|i| if i == 100 { 10 } else { 1 }).collect();
        assert_eq!(turn_keep(4900, &long, 2048, &marker), 4096);
    }

    /// Reuse snaps DOWN to the chunk grid of a cold prefill: the warm tail must be the
    /// cold run's exact tail chunks, or the boundary arithmetic differs and greedy flips.
    #[test]
    fn reuse_snaps_down_to_a_cold_chunk_boundary() {
        assert_eq!(chunk_aligned_keep(1200, 1300, 512), 1024);
        assert_eq!(chunk_aligned_keep(512, 1300, 512), 512);
        assert_eq!(
            chunk_aligned_keep(511, 1300, 512),
            0,
            "below one chunk nothing is safe"
        );
    }

    /// A fully-cached prompt still re-prefills its final chunk: the last token must go
    /// through the forward to produce logits, from the same boundary a cold run used.
    #[test]
    fn a_fully_cached_prompt_reprefills_from_the_last_boundary() {
        assert_eq!(chunk_aligned_keep(1024, 1024, 512), 512);
        assert_eq!(chunk_aligned_keep(513, 513, 512), 512);
        assert_eq!(chunk_aligned_keep(512, 512, 512), 0);
    }

    /// The failure this exists for: a generation leaves its last sampled token in the
    /// list and out of the cache, so a repeat of the same prompt asked to resume from a
    /// position the cache never held.
    #[test]
    fn never_reuses_more_than_the_cache_holds() {
        let cached = [1u32, 2, 3, 4, 5];
        // Four rows written, five tokens named - the classic commit-delayed tail.
        assert_eq!(reusable_prefix(&cached, &[1, 2, 3, 4, 5], 4), 4);
        // A rejected speculative draft can trim several rows at once.
        assert_eq!(reusable_prefix(&cached, &[1, 2, 3, 4, 5], 2), 2);
    }

    #[test]
    fn a_shorter_divergence_still_wins() {
        // Divergence before the cache end is the binding limit, not kv_len.
        assert_eq!(reusable_prefix(&[1, 2, 9], &[1, 2, 3, 4], 3), 2);
    }

    #[test]
    fn an_empty_cache_reuses_nothing() {
        assert_eq!(reusable_prefix(&[1, 2, 3], &[1, 2, 3], 0), 0);
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::{reuse_verdict, Reuse};

    /// A backend that does not report a length is left alone: nothing is known, and
    /// guessing would be worse than the offset the caller already computed.
    #[test]
    fn a_cache_that_says_nothing_is_taken_at_its_word() {
        assert_eq!(reuse_verdict(None, 500), Reuse::AsAsked(500));
    }

    /// Short means the cache is a shorter prefix of the same tokens, which is sound to
    /// continue from. This is the shape that used to kill the forward.
    #[test]
    fn an_offset_past_the_last_row_comes_back_to_it() {
        assert_eq!(reuse_verdict(Some(347), 577), Reuse::Shorten(347));
    }

    /// Long means the trim did not take, so the rows past the offset belong to a prompt
    /// this one does not share and none of them may be read.
    #[test]
    fn a_trim_that_did_not_take_starts_cold() {
        assert_eq!(reuse_verdict(Some(900), 577), Reuse::Cold(900));
    }

    #[test]
    fn a_cache_that_matches_is_used_as_asked() {
        assert_eq!(reuse_verdict(Some(577), 577), Reuse::AsAsked(577));
    }
}

/// Whether a GGUF file declares `{architecture}.pooling_type`, meaning it is an embedding model.
///
/// Searches the metadata keys for one matching the pattern `{architecture}.pooling_type`.
/// Returns true if found, false otherwise.
pub(crate) fn declares_pooling(
    metadata_keys: impl IntoIterator<Item = impl AsRef<str>>,
    architecture: &str,
) -> bool {
    let pattern = format!("{architecture}.pooling_type");
    metadata_keys.into_iter().any(|k| k.as_ref() == pattern)
}

#[cfg(test)]
mod declares_pooling_tests {
    use super::declares_pooling;

    #[test]
    fn qwen3_with_pooling_type_declared() {
        let keys = ["qwen3.pooling_type", "general.architecture"];
        assert!(declares_pooling(keys, "qwen3"));
    }

    #[test]
    fn llama_without_pooling_type_declared() {
        let keys = ["general.architecture", "llama.vocab_size"];
        assert!(!declares_pooling(keys, "llama"));
    }

    #[test]
    fn no_metadata_keys() {
        let keys: Vec<&str> = vec![];
        assert!(!declares_pooling(keys, "qwen3"));
    }

    #[test]
    fn different_architecture() {
        let keys = ["qwen3.pooling_type", "general.architecture"];
        // The architecture must match
        assert!(!declares_pooling(keys, "llama"));
    }
}

/// Whether a block tensor, named after its `blk.N.` prefix, is a routed expert stack: the
/// weights and per-expert biases the host-expert placement keeps off the card. The router
/// (`ffn_gate_inp`) and the shared expert (`_shexp`) are not.
pub(crate) fn is_routed_expert_tensor(tail: &str) -> bool {
    let stem = tail.split('.').next().unwrap_or(tail);
    stem.ends_with("_exps")
}

/// Whether a checkpoint tensor is a packed projection (weights, zero points or scales) of a
/// transformer block.
fn packed_projection_in_block(name: &str) -> bool {
    name.contains(".layers.")
        && [".qweight", ".qzeros", ".scales"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

#[cfg(test)]
mod packed_projection_tests {
    use super::packed_projection_in_block;

    #[test]
    fn the_packed_projections_of_a_block_are_counted_and_nothing_else() {
        for name in [
            "model.layers.3.self_attn.q_proj.qweight",
            "model.layers.3.mlp.down_proj.qzeros",
            "model.layers.35.mlp.up_proj.scales",
        ] {
            assert!(packed_projection_in_block(name), "{name}");
        }
        for name in [
            "model.embed_tokens.weight",
            "model.layers.3.input_layernorm.weight",
            "lm_head.weight",
            "model.layers.3.self_attn.q_proj.bias",
        ] {
            assert!(!packed_projection_in_block(name), "{name}");
        }
    }
}

#[cfg(test)]
mod session_count_tests {
    use super::*;
    use crate::inference::engine::llm_engine::LlmEngine;

    /// An entry serves the model and the caller that wrote it, and no other.
    #[test]
    fn an_entry_serves_the_caller_that_wrote_it() {
        use crate::inference::engine::cache_scope::CacheScope;
        let entry = SessionState {
            tokens: vec![1, 2, 3],
            model_name: "m".to_string(),
            image_hash: None,
            image_prefix_len: 0,
            kv_len: 3,
            scope: CacheScope::of_key("a"),
        };
        assert!(entry.belongs_to("m", CacheScope::of_key("a")));
        assert!(
            !entry.belongs_to("m", CacheScope::of_key("b")),
            "another key"
        );
        assert!(!entry.belongs_to("m", CacheScope::COMMON), "no key");
        assert!(
            !entry.belongs_to("other", CacheScope::of_key("a")),
            "another model"
        );
    }

    /// The count is the conversations resident in the KV cache.
    /// It is 0 with nothing resident and 1 once the resident entry names tokens.
    #[tokio::test]
    async fn the_session_count_is_the_resident_conversation() {
        let engine = LlmEngine::with_config(Default::default());
        assert_eq!(engine.session_count().await, 0);
        let resident = |tokens: Vec<u32>| SessionState {
            kv_len: tokens.len(),
            tokens,
            model_name: "m".to_string(),
            image_hash: None,
            image_prefix_len: 0,
            scope: Default::default(),
        };
        engine
            .sessions
            .lock()
            .await
            .insert(GLOBAL_PROMPT_CACHE_KEY.to_string(), resident(Vec::new()));
        assert_eq!(
            engine.session_count().await,
            0,
            "an empty entry holds nothing"
        );
        engine
            .sessions
            .lock()
            .await
            .insert(GLOBAL_PROMPT_CACHE_KEY.to_string(), resident(vec![1, 2, 3]));
        assert_eq!(engine.session_count().await, 1);
    }
}

#[cfg(test)]
mod tower_tests {
    use super::*;
    use crate::inference::generic_transformer::block_draft_tests::{generic_of, toy_files};
    use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
    use crate::tensor::quantized::gguf_file::Value;
    use crate::tensor::quantized::GgmlDType;

    /// The band layout of the small text file.
    const LAYOUT: (&[u32], &[u32], &[u32]) = (&[0, 2, 0], &[1], &[1]);

    /// The width of the toy tower.
    const HIDDEN: usize = 8;

    /// The placeholder the toy tower splices at, and its id in the toy vocabulary.
    const PLACEHOLDER: (&str, u32) = ("<|image_pad|>", 5);

    /// A tensor of `dims` stored as F32, filled with small values.
    fn entry(name: &str, dims: &[usize]) -> GgufEntry {
        let n: usize = dims.iter().product();
        GgufEntry {
            name: name.to_string(),
            dims: dims.to_vec(),
            dtype: GgmlDType::F32,
            data: (0..n)
                .flat_map(|i| ((i % 7) as f32 * 0.01).to_le_bytes())
                .collect(),
        }
    }

    /// Writes at `path` a projector of one block for a text model `text_hidden` wide.
    fn write_projector(path: &std::path::Path, text_hidden: usize) {
        let h = HIDDEN;
        let s = |v: &str| Value::String(v.to_string());
        let metadata = [
            ("general.architecture", s("clip")),
            ("clip.projector_type", s("qwen3vl_merger")),
            ("clip.vision.block_count", Value::U32(1)),
            ("clip.vision.embedding_length", Value::U32(h as u32)),
            ("clip.vision.attention.head_count", Value::U32(2)),
        ]
        .map(|(k, v)| (k.to_string(), v));
        let entries = [
            entry("v.patch_embd.weight", &[h, 768]),
            entry("v.patch_embd.weight.1", &[h, 768]),
            entry("v.patch_embd.bias", &[h]),
            entry("v.position_embd.weight", &[16, h]),
            entry("v.blk.0.attn_qkv.weight", &[3 * h, h]),
            entry("v.blk.0.attn_qkv.bias", &[3 * h]),
            entry("v.blk.0.attn_out.weight", &[h, h]),
            entry("v.blk.0.attn_out.bias", &[h]),
            entry("v.blk.0.ln1.weight", &[h]),
            entry("v.blk.0.ln1.bias", &[h]),
            entry("v.blk.0.ln2.weight", &[h]),
            entry("v.blk.0.ln2.bias", &[h]),
            entry("v.blk.0.ffn_up.weight", &[2 * h, h]),
            entry("v.blk.0.ffn_up.bias", &[2 * h]),
            entry("v.blk.0.ffn_down.weight", &[h, 2 * h]),
            entry("v.blk.0.ffn_down.bias", &[h]),
            entry("v.post_ln.weight", &[h]),
            entry("v.post_ln.bias", &[h]),
            entry("mm.0.weight", &[4 * h, 4 * h]),
            entry("mm.0.bias", &[4 * h]),
            entry("mm.2.weight", &[text_hidden, 4 * h]),
            entry("mm.2.bias", &[text_hidden]),
        ];
        write_gguf_with_metadata(path, &metadata, &entries).unwrap();
    }

    /// A spliced tower that no card holds loads on the host, and the model reads images.
    #[test]
    fn a_spliced_tower_no_card_holds_loads_on_the_host() {
        let (file, _) = toy_files(LAYOUT, false);
        let text = generic_of(file);
        let dir = crate::test_dir("loken-host-tower");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mmproj.gguf");
        write_projector(&path, text.hidden_size());
        let model = try_wrap_with_vision(text, Some(&path), 0, &[PLACEHOLDER]);
        let _ = std::fs::remove_dir_all(&dir);
        let model = model.unwrap();
        assert!(model.is_qwen35_vision(), "the model reads images");
        assert_eq!(model.qwen35_image_token(), Some(PLACEHOLDER.1));
    }

    /// The dense llama toy checkpoint, placed on the host.
    fn dense_text() -> GenericHeteroTransformer {
        use crate::inference::load::awq_loader as awql;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors/dense_llama/plain");
        let cfg = awql::parse_config_json(root.to_str().unwrap()).unwrap();
        let shards = vec![root.join("model.safetensors").to_string_lossy().to_string()];
        let header = awql::synth_gguf_content(&cfg, awql::AwqTensorPresence::default());
        let ck = crate::inference::generic_transformer::DenseCheckpoint::open(
            &header,
            &shards,
            &cfg,
            Default::default(),
        )
        .unwrap();
        let plan = crate::inference::place::layer_executor::HeteroPlan::calculate_with_kv(
            cfg.n_layers,
            1 << 20,
            &[],
            &[],
            1.0,
            0,
        );
        GenericHeteroTransformer::from_dense_checkpoint(
            &ck,
            &HashMap::new(),
            &plan,
            KvQuant::Off,
            None,
            false,
            false,
        )
        .unwrap()
    }

    /// The hidden states of a spliced prompt give one row per position, the image's placeholder
    /// expanded to its merged grid, and leave no state: a second read gives the same rows.
    #[test]
    fn a_spliced_prompt_gives_one_row_per_position() {
        let text = dense_text();
        let hidden = text.hidden_size();
        let dir = crate::test_dir("loken-tower-rows");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mmproj.gguf");
        write_projector(&path, hidden);
        let model = try_wrap_with_vision(text, Some(&path), 0, &[PLACEHOLDER]);
        let _ = std::fs::remove_dir_all(&dir);
        let mut model = model.unwrap();
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(32, 32, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 5) as u8, 40])
        }));
        let item = crate::inference::media::image_processor::preprocess_qwen35vl(
            &image,
            crate::inference::engine::llm_engine::QWEN35_IMAGE_PREPROC,
            &Device::Cpu,
        )
        .unwrap();
        let (gh, gw) = item.1;
        let prompt = [1, PLACEHOLDER.1, 2];
        let rows = model
            .embed_all_hidden_vision(&prompt, std::slice::from_ref(&item))
            .unwrap();
        assert_eq!(rows.len(), 2 + (gh / 2) * (gw / 2));
        assert!(rows
            .iter()
            .all(|r| r.len() == hidden && r.iter().all(|x| x.is_finite())));
        let again = model
            .embed_all_hidden_vision(&prompt, std::slice::from_ref(&item))
            .unwrap();
        assert_eq!(rows, again);
    }

    /// The layers `[from, to)` of the tiny model at `path`, loaded as the engine loads a share.
    fn tiny_share(
        path: &std::path::Path,
        from: usize,
        to: usize,
        layers: usize,
    ) -> GenericHeteroTransformer {
        let plan = crate::inference::place::layer_executor::HeteroPlan::calculate_with_kv(
            to - from,
            1 << 20,
            &[],
            &[],
            1.0,
            0,
        )
        .shifted(from, layers);
        let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
        let bytes = g.mmap.clone();
        GenericHeteroTransformer::from_gguf(g.content, &bytes[..], &HashMap::new(), &plan).unwrap()
    }

    /// The logits as the bits each float holds, so a cut is compared without a tolerance.
    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// A model whose tower splices into its embeddings, cut on loopback: the head runs the
    /// tower and hands on the spliced rows with their positions.
    /// At every cut, head plus tail give the bits of the model run whole, for the prompt and
    /// the decode steps after it.
    #[test]
    fn a_cut_spliced_model_gives_the_bits_of_the_whole_model() {
        use crate::inference::engine::model_backend::ModelBackend;
        use crate::inference::engine::pipeline_head::PipelineHeadBackend;
        use crate::inference::generic_transformer::tiny_model;
        const LAYERS: usize = 3;
        let path = tiny_model::write("vision-cut", LAYERS);
        let dir = crate::test_dir("loken-vision-cut");
        std::fs::create_dir_all(&dir).unwrap();
        let projector = dir.join("mmproj.gguf");
        write_projector(&projector, tiny_model::load(&path, LAYERS).hidden_size());
        let with_tower =
            |text| try_wrap_with_vision(text, Some(&projector), 0, &[PLACEHOLDER]).unwrap();
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(32, 32, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 5) as u8, 40])
        }));
        let item = crate::inference::media::image_processor::preprocess_qwen35vl(
            &image,
            crate::inference::engine::llm_engine::QWEN35_IMAGE_PREPROC,
            &Device::Cpu,
        )
        .unwrap();
        let items = std::slice::from_ref(&item);
        let prompt = [1, PLACEHOLDER.1, 2, 9];
        let ids = |t: u32| Tensor::from_vec(vec![t], (1usize, 1usize), &Device::Cpu).unwrap();
        for cut in 1..LAYERS {
            let mut whole = with_tower(tiny_model::load(&path, LAYERS));
            let (want, next) = whole
                .forward_qwen35_vision(&prompt, items, &Device::Cpu)
                .unwrap();
            let tail = tiny_share(&path, cut, LAYERS, LAYERS);
            assert_eq!(tail.segment_unsupported_reason(), None, "cut at {cut}");
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let addr = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                crate::inference::serve::pipeline_segment::serve_segment(tail, None, listener)
                    .unwrap();
            });
            let head = match with_tower(tiny_share(&path, 0, cut, LAYERS)).take_generic() {
                Ok(model) => model,
                Err(_) => panic!("the share is a generic transformer"),
            };
            let mut head = match PipelineHeadBackend::connect(head, addr, cut) {
                Ok(head) => head,
                Err((_, e)) => panic!("{e}"),
            };
            assert!(
                head.is_qwen35_vision(),
                "cut at {cut}: the head reads images"
            );
            let (got, at) = head
                .forward_qwen35_vision(&prompt, items, &Device::Cpu)
                .unwrap();
            assert_eq!(at, next, "cut at {cut}: the next position");
            assert_eq!(bits(&got), bits(&want), "cut at {cut}: the spliced prompt");
            for (k, token) in [3u32, 7, 4].into_iter().enumerate() {
                let want = whole.forward(&ids(token), next + k).unwrap();
                let got = head.forward(&ids(token), next + k).unwrap();
                assert_eq!(bits(&got), bits(&want), "cut at {cut}: decode step {k}");
            }
            drop(head);
            server.join().unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
        tiny_model::remove(&path);
    }
}
