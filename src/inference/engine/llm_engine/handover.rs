//! Part of `impl LlmEngine`: a prompt read here for another instance, and a prompt whose reading
//! another instance did for this one.

use super::*;

impl LlmEngine {
    /// Reads `prompt` and answers the KV cache it leaves, the rows of the prompt's tokens, as the
    /// bytes of a handover (see `distributed::kv_handover`).
    /// `probe` hears the reading as it goes.
    pub async fn read_prompt_for_peer(
        &self,
        prompt: &str,
        probe: Option<std::sync::Arc<crate::request_metrics::RequestProbe>>,
    ) -> AnyResult<Vec<u8>> {
        // A placement that refuses the hand-over says why before it reads the prompt.
        if let Some(why) = self.handover_refusal().await {
            return Err(anyhow!("this instance hands no prompt over: {why}"));
        }
        let params = GenerationParams {
            max_tokens: Some(1),
            temperature: Some(0.0),
            for_peer: true,
            probe,
            ..Default::default()
        };
        self.generate(prompt, params)
            .await
            .map_err(|e| anyhow!("{e}"))?;
        let model_state = self.model_state.clone();
        let prompt = prompt.to_string();
        let scope = crate::inference::engine::cache_scope::CacheScope::current();
        tokio::task::spawn_blocking(move || -> AnyResult<Vec<u8>> {
            let mut guard = model_state.blocking_lock();
            let state = guard.as_mut().ok_or_else(|| anyhow!("no model loaded"))?;
            state.model.set_cache_scope(scope);
            let tokens = super::encode_prompt(&state.tokenizer, prompt.as_str())
                .map_err(|e| anyhow!("tokenize: {e}"))?
                .get_ids()
                .to_vec();
            handover_of(state.model.as_ref(), &tokens)
        })
        .await?
    }

    /// Why the loaded model, where it sits, takes and gives no prompt hand-over.
    /// `None` when it does, or when no model is loaded.
    pub(crate) async fn handover_refusal(&self) -> Option<&'static str> {
        let mut guard = self.model_state.lock().await;
        handover_refusal(guard.as_mut()?.model.as_mut())
    }

    /// The prefill chunk the loaded model reads a prompt at, where it sits.
    /// `None` when no model is loaded.
    #[cfg(test)]
    pub(crate) async fn prefill_chunk(&self) -> Option<usize> {
        let guard = self.model_state.lock().await;
        let shape = guard.as_ref()?.model.prefill_shape();
        Some(crate::inference::engine::model_backend::adaptive_prefill_chunk(shape))
    }
}

/// Why `model`, where it sits, takes and gives no prompt hand-over, or `None` when it does.
/// A state hand-over carries what a snapshot of rows cannot.
fn handover_refusal(
    model: &mut dyn crate::inference::engine::model_backend::ModelBackend,
) -> Option<&'static str> {
    if model.handover_carries_state() {
        return None;
    }
    model.generic_mut()?.kv_handover_refusal()
}

/// The handover of the snapshot holding `tokens`: the rows of the part of them it holds.
fn handover_of(
    model: &dyn crate::inference::engine::model_backend::ModelBackend,
    tokens: &[u32],
) -> AnyResult<Vec<u8>> {
    use crate::distributed::kv_handover::{encode, Handover, Header};
    if model.handover_carries_state() {
        // The snapshot's whole cache must be the prompt's own: a recurrent state, and a window
        // that ends past the prompt, cannot be cut back.
        let (held, state) = model
            .export_state_handover(tokens)?
            .ok_or_else(|| anyhow!("no snapshot holds the prompt"))?;
        return Ok(encode(&Handover {
            header: Header {
                tokens: tokens[..held].to_vec(),
                kv_len: held,
                dtype: 0,
                layout: kv_layout_id(model),
                layers: 0,
                state_len: state.len(),
            },
            rows: Vec::new(),
            state,
        }));
    }
    let (index, common) = model
        .best_kv_snapshot(tokens)
        .ok_or_else(|| anyhow!("no snapshot holds the prompt"))?;
    let (_, kv_len) = model
        .kv_snapshot_ref(index)
        .ok_or_else(|| anyhow!("kv snapshot {index} gone"))?;
    let held = common.min(kv_len);
    if held == 0 {
        return Err(anyhow!("the snapshot holds none of the prompt"));
    }
    if model
        .export_window_rows(index, held)?
        .iter()
        .any(Option::is_some)
    {
        return Err(anyhow!("a windowed layer's rows are not handed over"));
    }
    let rows = model.export_kv_rows(index, 0, held)?;
    Ok(encode(&Handover {
        header: Header {
            tokens: tokens[..held].to_vec(),
            kv_len: held,
            dtype: model.kv_snapshot_dtype(index).unwrap_or(0),
            layout: kv_layout_id(model),
            layers: rows.len(),
            state_len: 0,
        },
        rows,
        state: Vec::new(),
    }))
}

/// A prompt a peer handed over and this instance imported.
#[derive(Debug, Clone, Copy)]
pub(super) struct Landed {
    /// The prompt tokens the cache here held before the hand-over.
    pub held: usize,
    /// When the peer was asked.
    pub asked: std::time::Instant,
}

impl Landed {
    /// Records the hand-over in `rates` once the local read after it ended.
    /// Its time runs from the ask to now, so the restore and the rest of the read count.
    pub(super) fn note(
        &self,
        rates: &super::handover_rate::HandoverRates,
        peer: &str,
        prompt_len: usize,
    ) {
        rates.note_handover(
            peer,
            prompt_len.saturating_sub(self.held),
            self.asked.elapsed().as_secs_f64(),
        );
    }
}

/// Whether the prompt of the request `state` is about to serve is text alone: no image, no
/// Qwen3.5 image or video, and no clip when `clip` is false.
/// Only a prompt of text alone is handed to the prefill peer.
pub(super) fn prompt_is_text_alone(state: &LoadedModelState, clip: bool) -> bool {
    !clip
        && !(state.model.is_vision_model() && state.image_embeds.is_some())
        && state.qwen35_vision.is_empty()
}

/// Has the instance at `peer` read `prompt` when the cache here is at least a prefill chunk short
/// of the whole and `rates` say a hand-over takes no longer than reading the rest here.
/// Imports what it hands back as a snapshot that the prefix reuse then restores.
/// Anything that goes wrong leaves the prompt to be read here.
/// Returns the hand-over when the peer's prompt was imported.
/// The caller records it with [`Landed::note`] after its local read.
pub(super) fn pull_prompt_from_peer(
    model: &mut dyn crate::inference::engine::model_backend::ModelBackend,
    rates: &super::handover_rate::HandoverRates,
    model_name: &str,
    prompt: &str,
    prompt_tokens: &[u32],
    peer: &str,
) -> Option<Landed> {
    use crate::distributed::kv_handover::decode_for;
    use crate::distributed::prefill_stream;
    let carries_state = model.handover_carries_state();
    if !carries_state && (model.kv_layout().is_none() || !model.capabilities().trim_kv) {
        return None;
    }
    // The chunk the model's own prefill runs at, from the same sizing.
    let chunk =
        crate::inference::engine::model_backend::adaptive_prefill_chunk(model.prefill_shape());
    let held = if carries_state {
        model.state_snapshot_len(prompt_tokens).unwrap_or(0)
    } else {
        model.best_kv_snapshot(prompt_tokens).map_or(0, |(_, c)| c)
    };
    if prompt_tokens.len() < held + chunk {
        return None;
    }
    // A placement that cannot take the hand-over does not ask the peer for it.
    if let Some(why) = handover_refusal(model) {
        warn!(
            "prefill peer {peer}: this instance takes no hand-over: {why}; the prompt is read here"
        );
        return None;
    }
    if !rates.peer_reads(peer, prompt_tokens.len(), prompt_tokens.len() - held) {
        return None;
    }
    // The request's probe hears that its prompt is being read while the peer reads it.
    let total = prompt_tokens.len() - held;
    // An abandoned request reads nothing more, here or on the local path.
    crate::request_metrics::note_prefill(0, total).ok()?;
    let started = std::time::Instant::now();
    // The answer may be no longer than the rows of this prompt in this model's cache.
    // A state hand-over has no geometry to bound it here.
    let (layers, max) = match model.kv_layout() {
        Some((layers, kv_heads, head_dim)) if !carries_state => (
            layers,
            crate::distributed::kv_handover::max_rows_bytes(
                prompt_tokens.len(),
                layers,
                kv_heads,
                head_dim,
            ),
        ),
        _ => (0, u64::MAX),
    };
    // A long prompt takes the peer as long as it takes: the request has no deadline of its own.
    // The call ends once the membership detector marks the peer dead.
    let reply = crate::distributed::cluster_auth::send_blocking(
        reqwest::Client::new()
            .post(format!(
                "{}/api/cluster/prefill",
                peer.trim_end_matches('/')
            ))
            .header(
                reqwest::header::ACCEPT,
                format!("{}, application/octet-stream", prefill_stream::MEDIA_TYPE),
            )
            .json(&serde_json::json!({ "model": model_name, "prompt": prompt })),
    )
    .and_then(|r| r.error_for_status().map_err(Into::into))
    .map_err(|e| e.to_string())
    .and_then(|r| {
        let streamed = r
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(prefill_stream::accepted);
        if !streamed {
            // A peer without the streamed answer sends the handover alone.
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(
                &mut std::io::Read::take(r, max.saturating_add(1)),
                &mut bytes,
            )
            .map_err(|e| e.to_string())?;
            if bytes.len() as u64 > max {
                return Err(format!(
                    "its handover is past the {max} bytes this prompt fills"
                ));
            }
            return Ok(bytes);
        }
        // The tokens the peer has left to read are the ones this request has left.
        prefill_stream::read_within(std::io::BufReader::new(r), max, |done, of| {
            let left = of.saturating_sub(done) as usize;
            crate::request_metrics::relay_prefill(total.saturating_sub(left), total);
        })
    });
    let bytes = match reply {
        Ok(b) => b,
        Err(e) => {
            warn!("prefill peer {peer}: {e}; the prompt is read here");
            return None;
        }
    };
    let handover = match decode_for(&bytes, layers) {
        Ok(h) => h,
        Err(e) => {
            warn!("prefill peer {peer}: {e}; the prompt is read here");
            return None;
        }
    };
    let header = &handover.header;
    if header.layout != kv_layout_id(model) {
        warn!("prefill peer {peer}: its cache has another shape; the prompt is read here");
        return None;
    }
    if !prompt_tokens.starts_with(&header.tokens) {
        warn!(
            "prefill peer {peer}: it read other tokens than this prompt's; the prompt is read here"
        );
        return None;
    }
    if carries_state != (header.state_len > 0) {
        warn!("prefill peer {peer}: it handed over another kind of state; the prompt is read here");
        return None;
    }
    let (n, dtype, kv_len) = (header.tokens.len(), header.dtype, header.kv_len);
    if kv_len != n {
        warn!("prefill peer {peer}: its cache covers other positions than its tokens; the prompt is read here");
        return None;
    }
    let imported = if carries_state {
        model.import_state_handover(handover.header.tokens, &handover.state)
    } else {
        model.import_kv_snapshot(handover.header.tokens, kv_len, handover.rows, dtype)
    };
    match imported {
        Ok(()) => {
            info!(
                "prompt read by {peer}: {n} tokens, {:.1} MB handed over in {:.0} ms",
                bytes.len() as f64 / 1e6,
                started.elapsed().as_secs_f64() * 1e3
            );
            Some(Landed {
                held,
                asked: started,
            })
        }
        Err(e) => {
            warn!("prefill peer {peer}: import: {e}; the prompt is read here");
            None
        }
    }
}
