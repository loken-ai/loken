//! Part of `impl LlmEngine`: the generation of an engine that serves an encoder-decoder.
//!
//! The prompt is the encoder's input, whole.
//! The answer is what the decoder writes, from its start token to its end-of-sequence token.
//! No cache outlives a request: each one encodes its prompt again.

use super::generation_defaults::{fresh_seed, GenerationDefaults};
use super::params::FinishReason;
use super::*;
use crate::inference::model::encoder_decoder::{End, TextToText};

/// An encoder-decoder an engine serves, and the sampling values its checkpoint declares.
pub(super) struct Served {
    pub model: TextToText,
    pub defaults: GenerationDefaults,
}

/// The longest end of `text` that begins one of `stops`, in bytes.
fn held_back(text: &str, stops: &[String]) -> usize {
    stops
        .iter()
        .flat_map(|s| {
            (1..s.len())
                .rev()
                .filter(|&n| s.is_char_boundary(n) && text.ends_with(&s[..n]))
                .take(1)
        })
        .max()
        .unwrap_or(0)
}

/// The answer of `served` to `prompt` under `params`, each new piece of text handed to `send`.
///
/// A stop sequence ends the answer before it.
/// Text that may begin a stop sequence is held back until it does not.
/// The answer ends when `send` returns false or the request is cancelled.
fn answer(
    served: &Served,
    prompt: &str,
    params: &GenerationParams,
    send: &mut dyn FnMut(&str) -> bool,
) -> Result<GenerationResult, String> {
    let d = &served.defaults;
    let sampling = build_sampling_from(
        params.temperature.unwrap_or_else(|| d.temperature()),
        params.top_p.unwrap_or_else(|| d.top_p()),
        params.top_k.unwrap_or_else(|| d.top_k()),
    );
    let mut sampler =
        LogitsProcessor::from_sampling(params.seed.unwrap_or_else(fresh_seed), sampling);
    let max_tokens = params
        .max_tokens
        .unwrap_or(served.model.model().config().context);
    let stops: Vec<String> = params
        .stop_sequences
        .iter()
        .chain(&d.stop)
        .filter(|s| !s.is_empty())
        .cloned()
        .collect();
    let start = std::time::Instant::now();
    let mut first: Option<std::time::Duration> = None;
    let mut text = String::new();
    let mut sent = 0usize;
    let mut finish: Option<FinishReason> = None;
    let generated = served
        .model
        .generate(prompt, max_tokens, &mut sampler, &mut |piece| {
            first.get_or_insert_with(|| start.elapsed());
            if params.cancelled() {
                finish = Some(FinishReason::Disconnect);
                return false;
            }
            text.push_str(piece);
            // A stop sequence begins at or after the text sent: the text that may begin one is
            // held back.
            if let Some((at, stop)) = stops
                .iter()
                .filter_map(|s| text.find(s.as_str()).map(|at| (at, s)))
                .min_by_key(|(at, _)| *at)
            {
                if at > sent && !send(&text[sent..at]) {
                    finish = Some(FinishReason::Disconnect);
                    return false;
                }
                text.truncate(at);
                sent = text.len();
                finish = Some(FinishReason::StopSequence(stop.clone()));
                return false;
            }
            let ready = text.len() - held_back(&text, &stops);
            if ready > sent {
                if !send(&text[sent..ready]) {
                    finish = Some(FinishReason::Disconnect);
                    return false;
                }
                sent = ready;
            }
            true
        })
        .map_err(|e| e.to_string())?;
    if finish.is_none() && text.len() > sent {
        send(&text[sent..]);
    }
    let finish_reason = finish.unwrap_or(match generated.end {
        End::Eos | End::Stopped => FinishReason::Eos,
        End::Length => FinishReason::MaxTokens,
    });
    let prompt_ns = first.unwrap_or_else(|| start.elapsed()).as_nanos() as u64;
    Ok(GenerationResult {
        tokens: Vec::new(),
        text,
        prompt_eval_count: generated.input_tokens as u64,
        prompt_eval_duration: prompt_ns,
        eval_count: generated.tokens.len() as u64,
        eval_duration: (start.elapsed().as_nanos() as u64).saturating_sub(prompt_ns),
        cached_prompt_tokens: 0,
        finish_reason,
        logprobs: Vec::new(),
    })
}

impl LlmEngine {
    /// The encoder-decoder this engine serves, if it serves one.
    pub(super) fn text_to_text(&self) -> Option<Arc<Served>> {
        self.text_to_text
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Serve the encoder-decoder of the checkpoint at `dir` in place of a language model.
    pub(super) async fn load_text_to_text(
        &self,
        dir: std::path::PathBuf,
        defaults: GenerationDefaults,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let narrows = self.config.fidelity.narrows();
        let model = tokio::task::spawn_blocking(move || TextToText::load(&dir, narrows)).await??;
        *self.cached_model_size.lock().await = model.bytes();
        *self.text_to_text.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Arc::new(Served { model, defaults }));
        Ok(())
    }

    /// The answer of the encoder-decoder `served` to `prompt`.
    pub(super) async fn generate_text_to_text(
        &self,
        served: Arc<Served>,
        prompt: &str,
        params: GenerationParams,
    ) -> Result<GenerationResult, Box<dyn std::error::Error>> {
        let prompt = prompt.to_string();
        let result =
            tokio::task::spawn_blocking(move || answer(&served, &prompt, &params, &mut |_| true))
                .await??;
        Ok(result)
    }

    /// The answer of the encoder-decoder `served` to `prompt`, streamed piece by piece.
    ///
    /// The counts of the answer are left for the request as the last stream's stats.
    pub(super) fn stream_text_to_text(
        &self,
        served: Arc<Served>,
        prompt: &str,
        params: GenerationParams,
    ) -> tokio::sync::mpsc::Receiver<Result<String, String>> {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, String>>(4096);
        let stats = self.last_stream_stats.clone();
        let prompt = prompt.to_string();
        tokio::task::spawn_blocking(move || {
            let start = std::time::Instant::now();
            let sent = answer(&served, &prompt, &params, &mut |piece| {
                tx.blocking_send(Ok(piece.to_string())).is_ok()
            });
            match sent {
                Ok(r) => {
                    stats.publish(
                        params.probe.as_ref(),
                        StreamStats {
                            eval_count: r.eval_count,
                            eval_duration_ns: r.eval_duration,
                            prompt_eval_count: r.prompt_eval_count,
                            prompt_eval_duration_ns: r.prompt_eval_duration,
                            total_duration_ns: start.elapsed().as_nanos() as u64,
                            cached_prompt_tokens: 0,
                            finish_reason: r.finish_reason,
                            context_tokens: Vec::new(),
                        },
                    );
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(e));
                }
            }
        });
        rx
    }
}

#[cfg(test)]
mod tests {
    use super::held_back;

    /// The end of the text that begins a stop sequence is held back, and nothing else.
    #[test]
    fn the_start_of_a_stop_sequence_is_held_back() {
        let stops = vec!["</end>".to_string(), "##".to_string()];
        assert_eq!(held_back("Wie alt</e", &stops), 3);
        assert_eq!(held_back("Wie alt#", &stops), 1);
        assert_eq!(held_back("Wie alt", &stops), 0);
    }
}
