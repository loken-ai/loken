//! Part of `impl LlmEngine`: an encoder with a classification head, served through the classify,
//! score and pooling routes.
//!
//! The encoder gives the final hidden states of its input.
//! The engine's classification head reads them as it reads a language model's.
//! The encoder writes no tokens.

use super::*;
use crate::inference::engine::model_backend::ModelBackend;
use crate::inference::model::bert::{Classifier, Encoder};

/// An encoder served as the engine's model.
pub(crate) struct EncoderBackend(pub Encoder);

impl EncoderBackend {
    /// The ids of `x`, a `[1, n]` or `[n]` tensor of token ids.
    fn ids(x: &Tensor) -> crate::tensor::Result<Vec<u32>> {
        // MEMORY: bounded by 1 forward's token ids, 4 bytes each.
        x.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<u32>()
    }
}

impl ModelBackend for EncoderBackend {
    fn forward(&mut self, _: &Tensor, _: usize) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!(
            "an encoder writes no tokens: it answers the classify, score and pooling routes"
        )
    }

    fn embed_last_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<f32>> {
        let mut rows = self.0.hidden_rows(&Self::ids(x)?, None)?;
        rows.pop()
            .ok_or_else(|| crate::tensor::Error("encoder: no hidden state".into()))
    }

    fn embed_all_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.0.hidden_rows(&Self::ids(x)?, None)
    }

    fn embed_all_hidden_segments(
        &mut self,
        x: &Tensor,
        segments: &[u32],
    ) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.0.hidden_rows(&Self::ids(x)?, Some(segments))
    }

    fn reads_hidden_states(&self) -> bool {
        true
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Err(self)
    }

    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        Ok(self)
    }
}

/// The encoder classifier of the checkpoint directory `dir`, served as `model_id`.
///
/// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
/// precision.
pub(super) fn load_encoder_classifier(
    dir: &std::path::Path,
    model_id: &str,
    narrows: bool,
    generation_defaults: super::generation_defaults::GenerationDefaults,
) -> AnyResult<LoadedModelState> {
    let t0 = std::time::Instant::now();
    let Classifier {
        encoder,
        head,
        tokenizer,
        demand,
        placed,
    } = Classifier::load(dir, narrows).map_err(|e| anyhow!("{}: {e}", dir.display()))?;
    let cfg = encoder.config().clone();
    info!(
        "encoder {model_id} loaded in {:.1}s: {} layers on {}, {} labels",
        t0.elapsed().as_secs_f64(),
        cfg.layers,
        placed
            .segments
            .iter()
            .map(|s| format!("{}:{}-{}", s.kind, s.layer_start, s.layer_end))
            .collect::<Vec<_>>()
            .join(" "),
        head.num_labels(),
    );
    let vocab_size = tokenizer.get_vocab_size(true);
    // No token ends a generation: the encoder writes none.
    let eos_token_id = vocab_size as u32;
    Ok(LoadedModelState {
        name: model_id.to_string(),
        num_layers: cfg.layers,
        hidden_size: cfg.hidden,
        num_heads: cfg.heads,
        vocab_size,
        context_length: cfg.positions,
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
        eos_token_ids_extra: Vec::new(),
        file_size: demand.block_bytes + demand.head_bytes,
        model: Box::new(EncoderBackend(encoder)),
        tokenizer: std::sync::Arc::new(tokenizer),
        device: Device::Cpu,
        image_embeds: None,
        audio: None,
        qwen35_vision: Vec::new(),
        image_embed_cache: super::image_cache::ImageEmbedCache::new(),
        grammar_factory: std::sync::OnceLock::new(),
        pools: false,
        multi_vector: None,
        classifier: Some(std::sync::Arc::new(head)),
        decision_head: None,
        generation_defaults,
    })
}
