//! Image embeddings spliced into the text stream at a run of placeholder tokens, with the
//! multi-axis rotary positions of the Qwen3-VL family.
//!
//! A text token at scalar position `p` rotates at `(p, p, p)`, which is the one-axis
//! rotation, so text-only requests never come here. An image run of a `gh x gw` merged grid
//! starting at `p0` gives its `i`-th token `(p0, p0 + i / gw, p0 + i % gw)`, and the text
//! after it resumes at `p0 + max(gh, gw)`. Rotary pair `j` rotates by axis `j % 3`.

#[allow(unused_imports)]
use super::*;

/// The vision tower whose output replaces the placeholder run, and the placeholder's id.
pub struct SplicedVision {
    pub tower: crate::inference::model::qwen35::vision::Qwen35Vision,
    pub image_token: u32,
}

/// The speech tower whose output replaces the placeholder of a prompt.
#[cfg(feature = "audio")]
pub struct SplicedAudio {
    pub tower: crate::inference::model::audio_in::AudioTower,
}

/// Per-token `(t, h, w)` positions of `ids`: every run of `image_token` spans the merged
/// grid `grids[k]` of the `k`-th image.
pub fn mrope_positions(ids: &[u32], image_token: u32, grids: &[(usize, usize)]) -> Vec<[i32; 3]> {
    let mut out = Vec::with_capacity(ids.len());
    let mut p: i32 = 0;
    let mut image = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] == image_token {
            let (gh, gw) = grids.get(image).copied().unwrap_or((1, 1));
            let n = (gh * gw).min(ids.len() - i);
            for k in 0..n {
                out.push([p, p + (k / gw) as i32, p + (k % gw) as i32]);
            }
            p += gh.max(gw) as i32;
            i += n;
            image += 1;
        } else {
            out.push([p, p, p]);
            p += 1;
            i += 1;
        }
    }
    out
}

/// Rotary tables `[seq, rope_dim / 2]` for positions `pos`, pair `j` taking axis `j % 3`.
pub fn mrope_cos_sin(
    pos: &[[i32; 3]],
    rope_dim: usize,
    base: f32,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = rope_dim / 2;
    let inv = crate::inference::model::rope::inverse_frequencies(rope_dim, base);
    let mut cos = vec![0f32; pos.len() * half];
    let mut sin = vec![0f32; pos.len() * half];
    for (p, thw) in pos.iter().enumerate() {
        for (j, &f) in inv.iter().enumerate() {
            let a = thw[j % 3] as f32 * f;
            cos[p * half + j] = a.cos();
            sin[p * half + j] = a.sin();
        }
    }
    Ok((
        Tensor::from_vec(cos, (pos.len(), half), device)?,
        Tensor::from_vec(sin, (pos.len(), half), device)?,
    ))
}

/// The position the text after `pos` resumes at: past every axis of every row.
pub fn mrope_next(pos: &[[i32; 3]]) -> usize {
    pos.iter()
        .flat_map(|p| p.iter().copied())
        .max()
        .map_or(0, |m| m as usize + 1)
}

impl GenericHeteroTransformer {
    /// Splices the output of `tower` into the text stream at runs of `image_token`, for a tower
    /// read from a projector file beside the model's.
    pub fn attach_spliced_vision(
        &mut self,
        tower: crate::inference::model::qwen35::vision::Qwen35Vision,
        image_token: u32,
    ) {
        self.spliced_vision = Some(SplicedVision { tower, image_token });
    }

    /// The placeholder token a spliced image expands, when the model carries a tower.
    pub fn spliced_image_token(&self) -> Option<u32> {
        self.spliced_vision.as_ref().map(|v| v.image_token)
    }

    /// Prefills `prompt` with each of its placeholders expanded to the merged grid of the vision
    /// item of the same rank, an image or one temporal patch of a clip, and the tower's
    /// embeddings over it. `items` holds each item's patches and grid. Returns the last logits
    /// and the next decode position, the logical position past every prefilled one rather than
    /// the sequence length.
    pub fn forward_spliced_vision(
        &mut self,
        prompt: &[u32],
        items: &[(Tensor, (usize, usize))],
    ) -> Result<(Tensor, usize)> {
        let (logits, next) =
            self.spliced_vision_with(prompt, items, super::hetero::Outputs::Logits)?;
        let logits = logits.ok_or_else(|| crate::tensor::Error::msg("empty spliced prefill"))?;
        Ok((logits, next))
    }

    /// Every position's final hidden state after [`Self::forward_spliced_vision`]'s prefill of
    /// `prompt` and `items`, one `Vec<f32>` per expanded position, in order.
    ///
    /// The caches are emptied before and after, so the call leaves no state.
    /// No head runs.
    pub fn spliced_vision_rows(
        &mut self,
        prompt: &[u32],
        items: &[(Tensor, (usize, usize))],
    ) -> Result<Vec<Vec<f32>>> {
        self.trim_kv(0);
        let out = self.spliced_vision_with(prompt, items, super::hetero::Outputs::NormedRows);
        self.trim_kv(0);
        let (rows, _) = out?;
        let rows = rows.ok_or_else(|| crate::tensor::Error::msg("empty spliced prefill"))?;
        // MEMORY: bounded by the prompt: 1 normed row of `hidden` a position, each chunk run as
        // the prefill sizing plans.
        rows.to_vec2::<f32>()
    }

    /// The spliced prefill of [`Self::forward_spliced_vision`], giving back the last chunk's
    /// logits for [`super::hetero::Outputs::Logits`], or the normed rows of every chunk,
    /// F32 `[rows, hidden]`, for [`super::hetero::Outputs::NormedRows`].
    /// The second value is the next decode position.
    fn spliced_vision_with(
        &mut self,
        prompt: &[u32],
        items: &[(Tensor, (usize, usize))],
        outputs: super::hetero::Outputs,
    ) -> Result<(Option<Tensor>, usize)> {
        let (spliced, pos) = self.splice_prompt(prompt, items)?;
        let chunk = crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS;
        let mut logits = None;
        // The normed rows of every chunk, when they are asked for.
        let mut rows = Vec::new();
        let mut off = 0;
        while off < pos.len() {
            let n = chunk.min(pos.len() - off);
            let hidden = spliced.narrow(1, off, n)?;
            let (chunk_logits, normed) = self.at_mrope_positions(&pos[off..off + n], |m| {
                let (hidden, on_cuda) = m.run_layers(hidden, None, off, n)?;
                m.output_stage_with(hidden, on_cuda, n, false, outputs)
            })?;
            logits = chunk_logits;
            rows.extend(normed);
            off += n;
        }
        let next = mrope_next(&pos);
        if outputs == super::hetero::Outputs::NormedRows {
            // MEMORY: bounded by the prompt: 1 normed row of `hidden` a position.
            let all = Tensor::cat(&rows.iter().collect::<Vec<_>>(), 0)?;
            return Ok((Some(all), next));
        }
        Ok((logits, next))
    }

    /// The embeddings of `prompt` with the tower's rows of each item of `items` over the
    /// placeholder of the same rank, `[1, rows, hidden]`, and the M-RoPE position of each row.
    /// Each placeholder expands to the merged grid of its item.
    pub(crate) fn splice_prompt(
        &self,
        prompt: &[u32],
        items: &[(Tensor, (usize, usize))],
    ) -> Result<(Tensor, Vec<[i32; 3]>)> {
        let vision = self
            .spliced_vision
            .as_ref()
            .ok_or_else(|| crate::tensor::Error::msg("the model carries no vision tower"))?;
        let token = vision.image_token;
        let sentinels = prompt.iter().filter(|&&t| t == token).count();
        if sentinels != items.len() {
            return Err(crate::tensor::Error::msg(format!(
                "the prompt holds {sentinels} vision placeholders for {} items",
                items.len()
            )));
        }
        let emb_device = self.embeddings.embeddings().device().clone();
        let mut embeds = Vec::with_capacity(items.len());
        let mut grids = Vec::with_capacity(items.len());
        for (pixels, (gh, gw)) in items {
            let img = vision.tower.forward(pixels, *gh, *gw)?;
            // The tower merges the patch grid in squares of two.
            let (mh, mw) = (gh / 2, gw / 2);
            if img.dim(0)? != mh * mw {
                return Err(crate::tensor::Error::msg(format!(
                    "the tower gave {} rows for a {mh}x{mw} merged grid",
                    img.dim(0)?
                )));
            }
            embeds.push(img.to_device(&emb_device)?);
            grids.push((mh, mw));
        }
        let mut ids =
            Vec::with_capacity(prompt.len() + embeds.iter().map(|e| e.dims()[0]).sum::<usize>());
        // Where each item's run starts in the expanded ids.
        let mut runs = Vec::with_capacity(items.len());
        let mut item = 0;
        for &t in prompt {
            if t == token {
                runs.push(ids.len());
                ids.extend(std::iter::repeat_n(token, grids[item].0 * grids[item].1));
                item += 1;
            } else {
                ids.push(t);
            }
        }

        let id_tensor = Tensor::new(ids.as_slice(), &emb_device)?.unsqueeze(0)?;
        let text = self.embeddings.forward(&id_tensor)?;
        let hidden = text.dim(2)?;
        let mut parts = Vec::with_capacity(2 * items.len() + 1);
        let mut at = 0;
        for (start, img) in runs.iter().zip(&embeds) {
            if *start > at {
                parts.push(text.narrow(1, at, start - at)?);
            }
            let n = img.dim(0)?;
            parts.push(img.to_dtype(text.dtype())?.reshape((1, n, hidden))?);
            at = start + n;
        }
        if ids.len() > at {
            parts.push(text.narrow(1, at, ids.len() - at)?);
        }
        // MEMORY: bounded by the prompt: 1 embedding row a text token or an image row.
        let spliced = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1)?;

        Ok((spliced, mrope_positions(&ids, token, &grids)))
    }

    /// Runs `f` with every attention layer rotating its rows at the M-RoPE positions `pos`,
    /// one per row `f` runs.
    /// The layers rotate at their scalar positions again once `f` returns, whatever it gave.
    pub(crate) fn at_mrope_positions<T>(
        &mut self,
        pos: &[[i32; 3]],
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let out = self.set_mrope_rows(pos).and_then(|()| f(self));
        for layer in self.layers.iter_mut() {
            layer.rope_rows = None;
        }
        out
    }

    /// Sets the rotary tables of every attention layer to the M-RoPE positions `pos`.
    fn set_mrope_rows(&mut self, pos: &[[i32; 3]]) -> Result<()> {
        for layer in self.layers.iter_mut() {
            if matches!(layer.mixer, super::mixer::Mixer::Attention) {
                let rope_dim = match layer.rope_dim {
                    0 => layer.head_dim,
                    d => d,
                };
                let (cos, sin) =
                    mrope_cos_sin(pos, rope_dim, layer.rope_base, &layer.cos.device())?;
                layer.rope_rows = Some((
                    cos.to_dtype(layer.cos.dtype())?,
                    sin.to_dtype(layer.sin.dtype())?,
                ));
            }
        }
        Ok(())
    }
}

#[cfg(feature = "audio")]
impl GenericHeteroTransformer {
    /// Gives the model a speech tower. The tower's embeddings must be as wide as the model's.
    pub fn set_audio_tower(
        &mut self,
        tower: crate::inference::model::audio_in::AudioTower,
    ) -> Result<()> {
        if tower.embedding_width() != self.config.embedding_length {
            return Err(crate::tensor::Error::msg(format!(
                "the speech tower projects to {} and the model is {} wide",
                tower.embedding_width(),
                self.config.embedding_length
            )));
        }
        self.spliced_audio = Some(SplicedAudio { tower });
        Ok(())
    }

    /// The speech tower, when the model carries one.
    pub fn audio_tower(&self) -> Option<&crate::inference::model::audio_in::AudioTower> {
        self.spliced_audio.as_ref().map(|a| &a.tower)
    }
}

impl GenericHeteroTransformer {
    /// Prefills `prompt` with the token at `at` replaced by `embeds`, `[1, n, width]`.
    /// Returns the last logits and the sequence length, which is the next decode position.
    pub fn forward_spliced_audio(
        &mut self,
        prompt: &[u32],
        at: usize,
        embeds: &Tensor,
    ) -> Result<(Tensor, usize)> {
        if at >= prompt.len() {
            return Err(crate::tensor::Error::msg(
                "the audio placeholder is past the end of the prompt".to_string(),
            ));
        }
        let emb_device = self.embeddings.embeddings().device().clone();
        let ids = |part: &[u32]| -> Result<Tensor> { Tensor::new(part, &emb_device)?.unsqueeze(0) };
        let total = prompt.len() - 1 + embeds.dim(1)?;
        let logits =
            self.forward_with_audio_embeds(&ids(&prompt[..at])?, embeds, &ids(&prompt[at + 1..])?)?;
        Ok((logits, total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_positions_collapse_to_one_axis() {
        let dev = Device::Cpu;
        let (rope_dim, base, n) = (16usize, 1e7f32, 6usize);
        let pos: Vec<[i32; 3]> = (0..n as i32).map(|p| [p, p, p]).collect();
        let (c, s) = mrope_cos_sin(&pos, rope_dim, base, &dev).unwrap();
        let (c1, s1) =
            crate::inference::model::rope::precomput_freqs_cis_host(rope_dim, n, base, &dev)
                .unwrap();
        let v = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let d = |a: Vec<f32>, b: Vec<f32>| {
            a.iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        assert!(d(v(c), v(c1)) < 1e-5);
        assert!(d(v(s), v(s1)) < 1e-5);
    }

    #[test]
    fn an_image_run_takes_its_grid_positions() {
        let img = 7u32;
        let ids = [10u32, 20, img, img, img, img, 30];
        assert_eq!(
            mrope_positions(&ids, img, &[(2, 2)]),
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [2, 2, 3],
                [2, 3, 2],
                [2, 3, 3],
                [4, 4, 4],
            ]
        );
    }

    /// The text after an image taller than wide resumes past its height, and the runs of a
    /// video's frames take their grids in turn.
    #[test]
    fn the_text_resumes_past_the_larger_side_of_each_grid() {
        let img = 7u32;
        let ids = [img, img, img, 30, img, img, 40];
        assert_eq!(
            mrope_positions(&ids, img, &[(3, 1), (1, 2)]),
            vec![
                [0, 0, 0],
                [0, 1, 0],
                [0, 2, 0],
                [3, 3, 3],
                [4, 4, 4],
                [4, 4, 5],
                [6, 6, 6],
            ]
        );
    }
}
