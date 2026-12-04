//! The ALBERT encoder of the phonemes: one transformer layer shared by every pass.
//!
//! It follows `transformers.AlbertModel` with its default configuration: the embeddings of
//! the token, of its position and of segment 0 summed and normalised, projected to the hidden
//! width, then the shared layer applied `num_hidden_layers` times.
//! A single sequence attends to every position.

use super::weights::Weights;
use crate::tensor::layer::Linear;
use crate::tensor::{Result, Tensor};

/// The epsilon of every layer norm of `AlbertConfig`, its default.
const ALBERT_EPS: f32 = 1e-12;

pub struct Albert {
    words: Tensor,
    positions: Tensor,
    segment: Tensor,
    embed_norm: (Tensor, Tensor),
    mapping: Linear,
    query: Linear,
    key: Linear,
    value: Linear,
    dense: Linear,
    attention_norm: (Tensor, Tensor),
    ffn: Linear,
    ffn_output: Linear,
    full_norm: (Tensor, Tensor),
    heads: usize,
    passes: usize,
}

impl Albert {
    /// The encoder at `prefix`, with `heads` attention heads applied `passes` times.
    pub fn load(w: &Weights, prefix: &str, heads: usize, passes: usize) -> Result<Self> {
        let norm = |p: &str| -> Result<(Tensor, Tensor)> {
            Ok((w.get(&format!("{p}.weight"))?, w.get(&format!("{p}.bias"))?))
        };
        let layer = format!("{prefix}.encoder.albert_layer_groups.0.albert_layers.0");
        let segment = w
            .host(&format!("{prefix}.embeddings.token_type_embeddings.weight"))?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_device(&w.device)?;
        Ok(Self {
            words: w.get(&format!("{prefix}.embeddings.word_embeddings.weight"))?,
            positions: w.get(&format!("{prefix}.embeddings.position_embeddings.weight"))?,
            segment,
            embed_norm: norm(&format!("{prefix}.embeddings.LayerNorm"))?,
            mapping: w.linear(&format!("{prefix}.encoder.embedding_hidden_mapping_in"))?,
            query: w.linear(&format!("{layer}.attention.query"))?,
            key: w.linear(&format!("{layer}.attention.key"))?,
            value: w.linear(&format!("{layer}.attention.value"))?,
            dense: w.linear(&format!("{layer}.attention.dense"))?,
            attention_norm: norm(&format!("{layer}.attention.LayerNorm"))?,
            ffn: w.linear(&format!("{layer}.ffn"))?,
            ffn_output: w.linear(&format!("{layer}.ffn_output"))?,
            full_norm: norm(&format!("{layer}.full_layer_layer_norm"))?,
            heads,
            passes,
        })
    }

    /// The rows of the position table: the longest sequence the encoder reads.
    pub fn positions(&self) -> usize {
        self.positions.dims()[0]
    }

    /// `[n]` token ids to `[n, hidden]`.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let n = ids.elem_count();
        let pos = Tensor::from_vec((0..n as u32).collect::<Vec<u32>>(), vec![n], &ids.device())?;
        let x = self
            .words
            .index_select(ids, 0)?
            .add(&self.positions.index_select(&pos, 0)?)?
            .broadcast_add(&self.segment)?;
        let x = x.layer_norm(&self.embed_norm.0, Some(&self.embed_norm.1), ALBERT_EPS)?;
        let mut x = self.mapping.forward(&x)?;
        let hidden = x.dims2()?.1;
        let head = hidden / self.heads;
        let scale = 1.0 / (head as f32).sqrt();
        let split = |t: Tensor| -> Result<Tensor> {
            t.reshape(vec![n, self.heads, head])?
                .transpose(0, 1)?
                .contiguous()
        };
        for _ in 0..self.passes {
            let q = split(self.query.forward(&x)?)?;
            let k = split(self.key.forward(&x)?)?;
            let v = split(self.value.forward(&x)?)?;
            let scores = q
                .matmul(&k.transpose(1, 2)?.contiguous()?)?
                .affine(scale, 0.0)?;
            let ctx = scores.softmax_last_dim()?.matmul(&v)?;
            let ctx = ctx
                .transpose(0, 1)?
                .contiguous()?
                .reshape(vec![n, hidden])?;
            let attended = self.dense.forward(&ctx)?.add(&x)?.layer_norm(
                &self.attention_norm.0,
                Some(&self.attention_norm.1),
                ALBERT_EPS,
            )?;
            let ff = self
                .ffn_output
                .forward(&self.ffn.forward(&attended)?.gelu()?)?;
            x = ff.add(&attended)?.layer_norm(
                &self.full_norm.0,
                Some(&self.full_norm.1),
                ALBERT_EPS,
            )?;
        }
        Ok(x)
    }
}
