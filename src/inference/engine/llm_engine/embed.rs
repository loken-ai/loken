//! Part of `impl LlmEngine`, split out of the parent module.
//!
//! Rust lets one inherent impl live in several modules of a crate, so this is the
//! same impl - only the file changed. Methods that were private are `pub(super)`
//! here, which is the reach they had when they sat beside their callers.

use super::*;

impl LlmEngine {
    /// Generate an L2-normalized embedding for `input` using this engine's model.
    ///
    /// The model is treated as a Qwen3-Embedding-style encoder: the GGUF backing
    /// this engine (resolved by `model_id`) is loaded once into a cached
    /// `EmbeddingModel` (last-token pooling + L2 norm) and reused for every request.
    pub async fn generate_embeddings(
        &self,
        input: &str,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        // A text-image pair embeds the text with its own text tower.
        if let Some(pair) = self.dual_encoder() {
            let input = input.to_string();
            return Ok(tokio::task::spawn_blocking(move || pair.embed_text(&input)).await??);
        }
        // A model a batch worker serves waits for its requests, then leaves for the serial path.
        self.serve_serially_for_read().await;
        // Route through the ALREADY-LOADED model (last-token hidden + L2 norm), exactly
        // as rerank routes through its logits. Works with any dense llama-arch GGUF  -
        // an embedding model (qwen3-embedding, e5-mistral, ...) or a chat model as a
        // fallback. Replaces the old separate ACE-Step-encoder-only path that failed on
        // standard GGUFs with `no tensor layers.0.input_layernorm.weight`.
        let model_state = self.model_state.clone();
        let input = input.to_string();
        let inner = tokio::task::spawn_blocking(move || -> AnyResult<Vec<f32>> {
            let mut guard = model_state.blocking_lock();
            let state = guard
                .as_mut()
                .ok_or_else(|| anyhow!("Embedding model not loaded"))?;
            let encoding = super::encode_prompt(&state.tokenizer, input.as_str())
                .map_err(|e| anyhow!("embedding encode: {e}"))?;
            let ids: Vec<u32> = encoding.get_ids().to_vec();
            if ids.is_empty() {
                return Err(anyhow!("embedding: empty token sequence"));
            }
            let device = state.device.clone();
            let x = Tensor::new(ids.as_slice(), &device)?.unsqueeze(0)?;
            let mut feat = state.model.embed_last_hidden(&x)?;
            // L2-normalize (cosine-ready).
            let norm = feat.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for v in &mut feat {
                *v /= norm;
            }
            Ok(feat)
        })
        .await;
        match inner {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// Generate L2-normalized token embeddings for `input` using this engine's model.
    ///
    /// Returns one L2-normalized vector per token, in order.
    /// A multi-vector model projects each token's hidden state through its head first. The GGUF backing this
    /// engine is loaded once and reused. For text-image pairs (dual encoder), returns
    /// an error since token embeddings need a text-only model. Works with any dense
    /// llama-arch GGUF - an embedding model (qwen3-embedding, e5-mistral, ...) or a
    /// chat model as a fallback.
    pub async fn generate_token_embeddings(
        &self,
        input: &str,
    ) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        // A text-image pair does not support token embeddings.
        if self.dual_encoder().is_some() {
            return Err("token embeddings need a text model".into());
        }
        self.serve_serially_for_read().await;
        let model_state = self.model_state.clone();
        let input = input.to_string();
        let inner = tokio::task::spawn_blocking(move || -> AnyResult<Vec<Vec<f32>>> {
            let mut guard = model_state.blocking_lock();
            let state = guard
                .as_mut()
                .ok_or_else(|| anyhow!("Embedding model not loaded"))?;
            let encoding = super::encode_prompt(&state.tokenizer, input.as_str())
                .map_err(|e| anyhow!("embedding encode: {e}"))?;
            let ids: Vec<u32> = encoding.get_ids().to_vec();
            if ids.is_empty() {
                return Err(anyhow!("embedding: empty token sequence"));
            }
            let device = state.device.clone();
            let x = Tensor::new(ids.as_slice(), &device)?.unsqueeze(0)?;
            let rows = state.model.embed_all_hidden(&x)?;
            Ok(token_vectors(state.multi_vector.as_deref(), rows))
        })
        .await;
        match inner {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// Whether the loaded model is multi-vector: its checkpoint carries a multi-vector head.
    /// Returns false when no model is loaded.
    pub async fn is_multi_vector(&self) -> bool {
        self.model_state
            .lock()
            .await
            .as_ref()
            .is_some_and(|s| s.multi_vector.is_some())
    }

    /// `text` as the loaded multi-vector model reads a query, or a document when `query` is
    /// false: after the prefix its checkpoint declares.
    /// `text` itself for a model without a multi-vector head.
    pub async fn multi_vector_text(&self, text: &str, query: bool) -> String {
        let guard = self.model_state.lock().await;
        match guard.as_ref().and_then(|s| s.multi_vector.as_ref()) {
            Some(head) if query => head.query(text),
            Some(head) => head.document(text),
            None => text.to_string(),
        }
    }

    /// One L2-normalized vector per position of `prompt` with each placeholder of an image
    /// expanded to the image's rows, in order.
    ///
    /// `images` are encoded images, in the order of their placeholders in `prompt`.
    /// A multi-vector model projects each hidden state through its head first.
    /// The model must splice images into its text stream.
    pub async fn generate_vision_token_embeddings(
        &self,
        prompt: String,
        images: Vec<Vec<u8>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.serve_serially_for_read().await;
        let model_state = self.model_state.clone();
        tokio::task::spawn_blocking(move || -> Result<Vec<Vec<f32>>, String> {
            let mut guard = model_state.blocking_lock();
            let state = guard.as_mut().ok_or("Embedding model not loaded")?;
            if state.model.qwen35_image_token().is_none() {
                return Err("this model reads no images".into());
            }
            let ids: Vec<u32> = super::encode_prompt(&state.tokenizer, prompt.as_str())
                .map_err(|e| format!("embedding encode: {e}"))?
                .get_ids()
                .to_vec();
            let mut items = Vec::with_capacity(images.len());
            for bytes in &images {
                let image = crate::inference::media::image_processor::decode_image_oriented(bytes)
                    .map_err(|e| e.to_string())?;
                items.push(
                    crate::inference::media::image_processor::preprocess_qwen35vl(
                        &image,
                        super::QWEN35_IMAGE_PREPROC,
                        &state.device,
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            let rows = state
                .model
                .embed_all_hidden_vision(&ids, &items)
                .map_err(|e| e.to_string())?;
            Ok(token_vectors(state.multi_vector.as_deref(), rows))
        })
        .await
        .map_err(|e| e.to_string())?
    }

    /// Whether the loaded language model gives its final hidden states to the embedding,
    /// token vector and classification reads.
    /// Returns false when no language model is loaded.
    pub async fn reads_hidden_states(&self) -> bool {
        self.model_state
            .lock()
            .await
            .as_ref()
            .is_some_and(|s| s.model.reads_hidden_states())
    }

    /// Whether the loaded model embeds texts: a language model that gives its final hidden
    /// states, or a text-image pair with its own text tower.
    pub async fn embeds_texts(&self) -> bool {
        self.dual_encoder().is_some() || self.reads_hidden_states().await
    }

    /// Whether the loaded model is an embedding model (GGUF declares `{architecture}.pooling_type`).
    /// Returns false when no model is loaded.
    pub async fn pools(&self) -> bool {
        self.model_state
            .lock()
            .await
            .as_ref()
            .is_some_and(|s| s.pools)
    }

    /// The text-image pair this engine serves, if it serves one.
    fn dual_encoder(&self) -> Option<Arc<crate::inference::model::clip::pair::DualEncoder>> {
        self.dual_encoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Whether this engine embeds images: it serves a text-image pair.
    pub fn embeds_images(&self) -> bool {
        self.dual_encoder().is_some()
    }

    /// The L2-normalised embedding of an encoded image (any format the server decodes),
    /// from the text-image pair this engine serves.
    pub async fn generate_image_embedding(&self, bytes: Vec<u8>) -> Result<Vec<f32>, String> {
        let pair = self
            .dual_encoder()
            .ok_or("this model embeds texts only; an image needs a CLIP or SigLIP model")?;
        tokio::task::spawn_blocking(move || {
            let image = crate::inference::media::image_processor::decode_image_oriented(&bytes)
                .map_err(|e| e.to_string())?
                .to_rgb8();
            let (w, h) = (image.width() as usize, image.height() as usize);
            pair.embed_image(image.as_raw(), w, h)
                .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())?
    }
}

/// The vectors of `rows`, one final hidden state per token: through `head` when the model is
/// multi-vector, then L2-normalized.
fn token_vectors(
    head: Option<&crate::inference::model::embedding::multi_vector::MultiVector>,
    rows: Vec<Vec<f32>>,
) -> Vec<Vec<f32>> {
    match head {
        Some(head) => rows.iter().map(|r| head.vector(r)).collect(),
        None => rows
            .into_iter()
            .map(|mut v| {
                crate::inference::model::embedding::l2_normalize(&mut v);
                v
            })
            .collect(),
    }
}

/// The multi-vector head of the checkpoint the load opened, `None` when it is not
/// multi-vector.
///
/// A GGUF file is read by its pooling type and its `dense_2` projection.
/// A safetensors checkpoint is read by its sentence-transformers modules and its projection
/// names.
/// A head that does not read `hidden` values is dropped with a warning.
pub(super) fn read_multi_vector(
    content: &gguf_file::Content,
    arch: &str,
    mmap: &Mmap,
    awq: &Option<(String, Vec<String>)>,
    split: &Option<crate::tensor::quantized::gguf_source::SplitGguf>,
    hidden: usize,
) -> Option<crate::inference::model::embedding::multi_vector::MultiVector> {
    use crate::inference::model::embedding::multi_vector;
    use crate::tensor::quantized::gguf_source::{GgufMeta, GgufSource};
    let values = |t: Tensor| -> Option<(Vec<f32>, Vec<usize>)> {
        let dims = t.dims().to_vec();
        // MEMORY: bounded by 1 weight of the projection.
        let v = t
            .to_dtype(crate::tensor::DType::F32)
            .ok()?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        Some((v, dims))
    };
    let head = if let Some((dir, shards)) = awq {
        let st = unsafe { crate::tensor::safetensors_io::MmapedSafetensors::multi(shards) }.ok()?;
        let names = st.names();
        let fetch = |n: &str| {
            names
                .contains(&n)
                .then(|| st.load(n, &Device::Cpu).ok())
                .flatten()
                .and_then(values)
        };
        match multi_vector::read_safetensors(std::path::Path::new(dir), &fetch) {
            Ok(head) => head,
            Err(e) => {
                warn!("multi-vector head not read: {e}");
                None
            }
        }
    } else {
        let fetch = |n: &str| -> Option<(Vec<f32>, Vec<usize>)> {
            let q = match split {
                Some(s) => {
                    s.info(n)?;
                    s.tensor(n, &Device::Cpu).ok()?
                }
                None => {
                    content.tensor_infos.get(n)?;
                    content
                        .tensor(&mut std::io::Cursor::new(&mmap[..]), n, &Device::Cpu)
                        .ok()?
                }
            };
            // MEMORY: bounded by 1 weight of the projection.
            // CONVERSION: the projection is a few small tensors read to host f32 once at load.
            values(q.dequantize(&Device::Cpu).ok()?)
        };
        let pooling = content
            .metadata
            .get(&format!("{arch}.pooling_type"))
            .and_then(|v| v.to_u64().ok());
        multi_vector::read_gguf(pooling, &fetch)
    }?;
    match head.hidden() {
        Some(h) if h != hidden => {
            warn!("multi-vector head reads {h} values, the model gives {hidden}: not served");
            None
        }
        _ => Some(head),
    }
}
