//! StyleTTS2 with an iSTFTNet decoder: speech whose voice is a style vector.
//!
//! Phonemes pass through an ALBERT encoder and a prosody predictor that gives each phoneme its
//! frames, its pitch and its energy.
//! A text encoder and a style-conditioned decoder then draw the magnitude and the phase of a
//! short-time spectrum, which an inverse STFT turns into the waveform.
//! A voice is a file of style rows, one per phoneme count: a chunk of `n` phonemes takes row
//! `n - 1`.
//!
//! Every width, kernel and count is read from `config.json` and from the tensors.
//! The constants of the reference implementation that the files do not carry are named where
//! they are used.

mod albert;
mod blocks;
pub mod generator;
mod weights;

#[cfg(test)]
mod tests;

use crate::inference::media::phonemize::Front;
use crate::tensor::layer::{BiLstm, Conv1d, Conv1dConfig, Linear};
use crate::tensor::{Device, Error, Result, Tensor};
use albert::Albert;
use blocks::{leaky, scale_shift, AdaResBlock, BLOCK_SLOPE, NORM_EPS};
use generator::{Draws, Generator};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use weights::Weights;

pub use generator::SAMPLE_RATE;

/// The iSTFTNet generator of `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct IstftConfig {
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub gen_istft_n_fft: usize,
    pub gen_istft_hop_size: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
}

/// The ALBERT encoder of `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct PlBertConfig {
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
}

/// The part of `config.json` the forward pass reads.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub style_dim: usize,
    pub text_encoder_kernel_size: usize,
    pub plbert: PlBertConfig,
    pub istftnet: IstftConfig,
    /// Phoneme symbol to token id.
    pub vocab: HashMap<String, u32>,
}

/// Whether a configuration declares a StyleTTS2 model with an iSTFTNet decoder: an
/// `istftnet` generator and a `plbert` encoder.
pub fn declares(config: &serde_json::Value) -> bool {
    config.get("istftnet").is_some_and(|v| v.is_object())
        && config.get("plbert").is_some_and(|v| v.is_object())
}

/// The torch file of the weights in `dir`: its only `.pth`.
pub fn weights_file(dir: &Path) -> std::result::Result<PathBuf, String> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "pth"))
        .collect();
    found.sort();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(format!("{} holds no .pth weights", dir.display())),
        _ => Err(format!(
            "{} holds {} .pth files, and the weights must be one",
            dir.display(),
            found.len()
        )),
    }
}

/// The voices of a checkpoint: each file of its `voices` directory, by its stem.
pub struct Voices {
    rows: HashMap<String, Vec<f32>>,
    /// The width of a row: the decoder's style then the predictor's.
    width: usize,
}

impl Voices {
    /// Every `.pt` file of `dir/voices`, each a tensor `[rows, 1, width]`.
    pub fn read(dir: &Path, width: usize) -> Result<Self> {
        let vdir = dir.join("voices");
        let mut rows = HashMap::new();
        let entries = std::fs::read_dir(&vdir)
            .map_err(|e| Error(format!("styletts2: {}: {e}", vdir.display())))?;
        for e in entries.flatten() {
            let p = e.path();
            if !p.extension().is_some_and(|x| x == "pt") {
                continue;
            }
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let path = p
                .to_str()
                .ok_or_else(|| Error(format!("styletts2: path {p:?} is not UTF-8")))?;
            let t = crate::tensor::pth::read_pt_tensor(path)?;
            if t.elem_count() % width != 0 {
                return Err(Error(format!(
                    "styletts2: voice {stem} holds {} values, not rows of {width}",
                    t.elem_count()
                )));
            }
            // MEMORY: bounded by the rows of 1 voice file.
            rows.insert(stem.to_string(), t.to_vec_f32());
        }
        if rows.is_empty() {
            return Err(Error(format!(
                "styletts2: {} holds no voice",
                vdir.display()
            )));
        }
        Ok(Self { rows, width })
    }

    /// The voice names, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.rows.keys().cloned().collect();
        names.sort();
        names
    }

    /// Whether `name` is a voice of the checkpoint.
    pub fn has(&self, name: &str) -> bool {
        self.rows.contains_key(name)
    }

    /// The style row of `voice` for a chunk of `phonemes` phoneme symbols.
    ///
    /// The row is the one of the reference pipeline, `phonemes - 1`, within the file's rows.
    pub fn row(&self, voice: &str, phonemes: usize) -> Result<&[f32]> {
        let rows = self
            .rows
            .get(voice)
            .ok_or_else(|| Error(format!("styletts2: no voice '{voice}'")))?;
        let count = rows.len() / self.width;
        let at = phonemes.saturating_sub(1).min(count.saturating_sub(1));
        Ok(&rows[at * self.width..][..self.width])
    }

    /// The bytes the voices take on the host.
    pub fn bytes(&self) -> u64 {
        self.rows.values().map(|r| 4 * r.len() as u64).sum()
    }
}

/// What one chunk gives: the waveform and the frames of each token.
pub struct Spoken {
    pub audio: Vec<f32>,
    pub durations: Vec<u32>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
}

/// The text encoder: an embedding, convolutions each followed by a channel norm and a leaky
/// ReLU, and a bidirectional LSTM.
struct TextEncoder {
    embedding: Tensor,
    cnn: Vec<(Conv1d, Tensor, Tensor)>,
    lstm: BiLstm,
}

/// One step of the duration encoder: an LSTM and the style-conditioned layer norm after it.
struct DurationStep {
    lstm: BiLstm,
    norm: Linear,
}

/// The style-conditioned decoder before the generator.
struct Decoder {
    f0_conv: Conv1d,
    n_conv: Conv1d,
    encode: AdaResBlock,
    asr_res: Conv1d,
    decode: Vec<AdaResBlock>,
    generator: Generator,
}

pub struct StyleTts2 {
    pub config: Config,
    albert: Albert,
    bert_encoder: Linear,
    duration_steps: Vec<DurationStep>,
    lstm: BiLstm,
    duration_proj: Linear,
    shared: BiLstm,
    f0: Vec<AdaResBlock>,
    n: Vec<AdaResBlock>,
    f0_proj: Conv1d,
    n_proj: Conv1d,
    text: TextEncoder,
    decoder: Decoder,
    device: Device,
}

impl StyleTts2 {
    /// The configuration of the checkpoint at `dir`.
    pub fn read_config(dir: &Path) -> Result<Config> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error(format!("styletts2: {}: {e}", path.display())))?;
        serde_json::from_str(&text)
            .map_err(|e| Error(format!("styletts2: {}: {e}", path.display())))
    }

    /// The model of the checkpoint at `dir`, built on `device`.
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let config = Self::read_config(dir)?;
        let path = weights_file(dir).map_err(|e| Error(format!("styletts2: {e}")))?;
        let w = Weights::read(&path, device)?;
        Self::build(config, &w)
    }

    /// The model of the checkpoint `weights` describes, built on its device.
    pub fn build(config: Config, w: &Weights) -> Result<Self> {
        for name in ["bert.", "predictor.F0.", "decoder.generator."] {
            if !w.has_prefix(name) {
                return Err(Error(format!(
                    "styletts2: the checkpoint has no tensor under `{name}`"
                )));
            }
        }
        let albert = Albert::load(
            w,
            "bert",
            config.plbert.num_attention_heads,
            config.plbert.num_hidden_layers,
        )?;
        // The duration encoder alternates an LSTM, at the even indices, and its norm.
        let duration_steps = (0..)
            .take_while(|i| {
                w.has(&format!(
                    "predictor.text_encoder.lstms.{}.weight_ih_l0",
                    2 * i
                ))
            })
            .map(|i| {
                Ok(DurationStep {
                    lstm: w.lstm(&format!("predictor.text_encoder.lstms.{}", 2 * i))?,
                    norm: w.linear(&format!("predictor.text_encoder.lstms.{}.fc", 2 * i + 1))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let blocks = |stem: &str| -> Result<Vec<AdaResBlock>> {
            (0..w.count(stem, "conv1.bias"))
                .map(|i| AdaResBlock::load(w, &format!("{stem}.{i}")))
                .collect()
        };
        let k = config.text_encoder_kernel_size;
        let cnn = (0..w.count("text_encoder.cnn", "0.bias"))
            .map(|i| {
                Ok((
                    w.conv(
                        &format!("text_encoder.cnn.{i}.0"),
                        Conv1dConfig {
                            padding: (k - 1) / 2,
                            ..Default::default()
                        },
                    )?,
                    w.get(&format!("text_encoder.cnn.{i}.1.gamma"))?,
                    w.get(&format!("text_encoder.cnn.{i}.1.beta"))?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let halve = Conv1dConfig {
            padding: 1,
            stride: 2,
            ..Default::default()
        };
        let decoder = Decoder {
            f0_conv: w.conv("decoder.F0_conv", halve)?,
            n_conv: w.conv("decoder.N_conv", halve)?,
            encode: AdaResBlock::load(w, "decoder.encode")?,
            asr_res: w.conv("decoder.asr_res.0", Conv1dConfig::default())?,
            decode: blocks("decoder.decode")?,
            generator: Generator::load(w, "decoder.generator", &config.istftnet)?,
        };
        Ok(Self {
            albert,
            bert_encoder: w.linear("bert_encoder")?,
            duration_steps,
            lstm: w.lstm("predictor.lstm")?,
            duration_proj: w.linear("predictor.duration_proj.linear_layer")?,
            shared: w.lstm("predictor.shared")?,
            f0: blocks("predictor.F0")?,
            n: blocks("predictor.N")?,
            f0_proj: w.conv("predictor.F0_proj", Conv1dConfig::default())?,
            n_proj: w.conv("predictor.N_proj", Conv1dConfig::default())?,
            text: TextEncoder {
                embedding: w.get("text_encoder.embedding.weight")?,
                cnn,
                lstm: w.lstm("text_encoder.lstm")?,
            },
            decoder,
            device: w.device.clone(),
            config,
        })
    }

    /// The device the model runs on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The most phoneme symbols one chunk holds: the encoder's positions less the 2 boundary
    /// tokens.
    pub fn phoneme_budget(&self) -> usize {
        self.albert.positions().saturating_sub(2)
    }

    /// The width of a voice row: the decoder's style then the predictor's.
    pub fn style_width(&self) -> usize {
        2 * self.config.style_dim
    }

    /// The token ids of `phonemes`, between the boundary token 0 at both ends.
    ///
    /// A symbol outside the vocabulary is refused by name.
    pub fn tokens(&self, phonemes: &str) -> Result<Vec<u32>> {
        let mut ids = vec![0u32];
        let mut buf = [0u8; 4];
        for c in phonemes.chars() {
            let key: &str = c.encode_utf8(&mut buf);
            match self.config.vocab.get(key) {
                Some(&id) => ids.push(id),
                None => {
                    return Err(Error(format!(
                        "styletts2: the phoneme '{c}' (U+{:04X}) is not in the model's vocabulary",
                        c as u32
                    )))
                }
            }
        }
        ids.push(0);
        Ok(ids)
    }

    /// The waveform of one chunk of `phonemes`, in the voice whose style row is `row`, at
    /// `speed` times the predicted pace, with the generator's draws from `draws`.
    pub fn speak(
        &self,
        phonemes: &str,
        row: &[f32],
        speed: f32,
        draws: &mut Draws,
    ) -> Result<Spoken> {
        let ids = self.tokens(phonemes)?;
        if ids.len() > self.albert.positions() {
            return Err(Error(format!(
                "styletts2: {} tokens exceed the encoder's {} positions",
                ids.len(),
                self.albert.positions()
            )));
        }
        let sd = self.config.style_dim;
        if row.len() != 2 * sd {
            return Err(Error(format!(
                "styletts2: a style row of {} values, the model takes {}",
                row.len(),
                2 * sd
            )));
        }
        let dev = &self.device;
        let n = ids.len();
        let ids_t = Tensor::from_vec(ids.clone(), vec![n], dev)?;
        let s_dec = Tensor::from_vec(row[..sd].to_vec(), vec![1, sd], dev)?;
        let s_pred = Tensor::from_vec(row[sd..].to_vec(), vec![1, sd], dev)?;
        let s_rows = |rows: usize| -> Result<Tensor> {
            Tensor::from_vec(row[sd..].repeat(rows), vec![rows, sd], dev)
        };

        // Prosody: durations, then pitch and energy per frame.
        let bert = self.albert.forward(&ids_t)?;
        let d_en = self.bert_encoder.forward(&bert)?;
        let style_n = s_rows(n)?;
        let mut d = Tensor::cat(&[&d_en, &style_n], 1)?; // MEMORY: bounded by the tokens of 1 chunk.
        for step in &self.duration_steps {
            let x = step.lstm.forward(&d)?;
            let channels = x.dims2()?.1;
            let (gamma, beta) = scale_shift(&step.norm, &s_pred, channels)?;
            let x = x.layer_norm(&gamma, Some(&beta), NORM_EPS)?;
            d = Tensor::cat(&[&x, &style_n], 1)?; // MEMORY: bounded by the tokens of 1 chunk.
        }
        crate::inference::serve::cancel::scoped::bail()?;
        let x = self.lstm.forward(&d)?;
        let logits = self.duration_proj.forward(&x)?.sigmoid()?;
        let sums = logits.sum_keepdim(1)?.to_vec_f32();
        let durations: Vec<u32> = sums
            .iter()
            .map(|s| ((s / speed).round_ties_even()).max(1.0) as u32)
            .collect();
        let frames: usize = durations.iter().map(|&d| d as usize).sum();
        let index: Vec<u32> = durations
            .iter()
            .enumerate()
            .flat_map(|(i, &d)| std::iter::repeat_n(i as u32, d as usize))
            .collect();
        let index = Tensor::from_vec(index, vec![frames], dev)?;
        let en = d.index_select(&index, 0)?;
        let shared = self
            .shared
            .forward(&en)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?;
        let mut f0 = shared.clone();
        for b in &self.f0 {
            f0 = b.forward(&f0, &s_pred)?;
        }
        let f0 = self.f0_proj.forward(&f0)?;
        let mut nn = shared;
        for b in &self.n {
            nn = b.forward(&nn, &s_pred)?;
        }
        let nn = self.n_proj.forward(&nn)?;
        crate::inference::serve::cancel::scoped::bail()?;

        // Text: the encoder's channels repeated over each token's frames.
        let mut t = self
            .text
            .embedding
            .index_select(&ids_t, 0)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?;
        for (conv, gamma, beta) in &self.text.cnn {
            let y = conv.forward(&t)?;
            let y = y
                .squeeze(0)?
                .transpose(0, 1)?
                .contiguous()?
                .layer_norm(gamma, Some(beta), NORM_EPS)?
                .transpose(0, 1)?
                .contiguous()?
                .unsqueeze(0)?;
            t = leaky(&y, BLOCK_SLOPE)?;
        }
        let t = t.squeeze(0)?.transpose(0, 1)?.contiguous()?;
        let t_en = self.text.lstm.forward(&t)?;
        let asr = t_en
            .index_select(&index, 0)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?;

        // Decoder and generator.
        let dec = &self.decoder;
        let f0c = dec.f0_conv.forward(&f0)?;
        let nc = dec.n_conv.forward(&nn)?;
        let mut x = dec
            .encode
            .forward(&Tensor::cat(&[&asr, &f0c, &nc], 1)?, &s_dec)?; // MEMORY: bounded by the frames of 1 chunk.
        let asr_res = dec.asr_res.forward(&asr)?;
        let mut residual = true;
        for b in &dec.decode {
            if residual {
                x = Tensor::cat(&[&x, &asr_res, &f0c, &nc], 1)?; // MEMORY: bounded by the frames of 1 chunk.
            }
            x = b.forward(&x, &s_dec)?;
            if b.upsamples() {
                residual = false;
            }
        }
        let f0 = f0.to_vec_f32();
        let audio = dec.generator.forward(&x, &s_dec, &f0, draws)?;
        Ok(Spoken {
            audio,
            durations,
            f0,
            n: nn.to_vec_f32(),
        })
    }
}

/// The voice names of the checkpoint at `dir`: the stems of its `voices/*.pt`, sorted.
pub fn voice_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir.join("voices"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "pt"))
        .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_string))
        .collect();
    names.sort();
    names
}

/// The voice of `names` a request asks for.
///
/// A name of the list is itself.
/// Another name is the voice of the list whose name ends with `_` and it, when one does: an
/// OpenAI preset such as `nova` names the checkpoint's voice of that name.
/// No name is `default` when the list holds it, else the first voice of the list.
pub fn resolve_voice(
    names: &[String],
    requested: Option<&str>,
    default: &str,
) -> std::result::Result<String, String> {
    let Some(asked) = requested.map(str::trim).filter(|v| !v.is_empty()) else {
        return names
            .iter()
            .find(|n| *n == default)
            .or_else(|| names.first())
            .cloned()
            .ok_or_else(|| "the checkpoint holds no voice".to_string());
    };
    if let Some(n) = names.iter().find(|n| *n == asked) {
        return Ok(n.clone());
    }
    let lower = asked.to_lowercase();
    let suffixed: Vec<&String> = names
        .iter()
        .filter(|n| n.rsplit_once('_').is_some_and(|(_, tail)| tail == lower))
        .collect();
    match suffixed.as_slice() {
        [one] => Ok((*one).clone()),
        _ => Err(format!(
            "voice '{asked}' is not a voice of this checkpoint; its voices: {}",
            names.join(", ")
        )),
    }
}

/// The language a voice speaks, from the first letter of its name, the convention of the
/// checkpoint's voice files (`LANG_CODES` of the reference pipeline).
pub fn voice_language(voice: &str) -> Option<&'static str> {
    match voice.chars().next()? {
        'a' => Some("en-us"),
        'b' => Some("en-gb"),
        'e' => Some("es"),
        'f' => Some("fr-fr"),
        'h' => Some("hi"),
        'i' => Some("it"),
        'p' => Some("pt-br"),
        'j' => Some("ja"),
        'z' => Some("zh"),
        _ => None,
    }
}

/// The gender of a voice, from the second letter of its name, the convention of the
/// checkpoint's voice files.
pub fn voice_gender(voice: &str) -> Option<&'static str> {
    match voice.chars().nth(1)? {
        'f' => Some("female"),
        'm' => Some("male"),
        _ => None,
    }
}

/// The front end of the language `language`, a BCP-47 code, with the espeak-ng voice of the
/// reference pipeline for the languages misaki reads through espeak-ng.
///
/// Japanese and Chinese need their own front ends, which this build does not carry.
pub fn front(language: &str) -> std::result::Result<Front, String> {
    let l = language.trim().to_lowercase().replace('_', "-");
    let primary = l.split('-').next().unwrap_or(&l);
    Ok(match (primary, l.as_str()) {
        ("en", "en-gb") | ("en", "en-uk") => Front::English { british: true },
        ("en", _) => Front::English { british: false },
        ("es", _) => Front::Espeak { voice: "es".into() },
        ("fr", _) => Front::Espeak {
            voice: "fr-fr".into(),
        },
        ("hi", _) => Front::Espeak { voice: "hi".into() },
        ("it", _) => Front::Espeak { voice: "it".into() },
        ("pt", _) => Front::Espeak {
            voice: "pt-br".into(),
        },
        _ => {
            return Err(format!(
                "this speech model speaks en, en-gb, es, fr, hi, it and pt; '{language}' is not one"
            ))
        }
    })
}

/// The phonemes of a prepared text, one string per run of lines, as the reference pipeline
/// cuts a text at its line breaks.
///
/// A run of words is phonemised by `front`.
/// A word given with its IPA takes that IPA in misaki's symbols.
/// A run that holds no phoneme gives no string.
pub fn phonemes_of(
    front: &Front,
    pieces: &[crate::inference::media::speech_text::Piece],
) -> std::result::Result<Vec<String>, String> {
    use crate::inference::media::speech_text::Piece;
    let mut segments: Vec<Vec<String>> = vec![Vec::new()];
    for piece in pieces {
        match piece {
            Piece::Text(text) => {
                let mut lines = text.split('\n').peekable();
                while let Some(line) = lines.next() {
                    if !line.trim().is_empty() {
                        let ps = front.phonemes(line)?;
                        if !ps.is_empty() {
                            segments.last_mut().expect("one segment").push(ps);
                        }
                    }
                    if lines.peek().is_some() {
                        segments.push(Vec::new());
                    }
                }
            }
            Piece::Ipa { ipa, .. } => {
                segments
                    .last_mut()
                    .expect("one segment")
                    .push(front.from_ipa(ipa));
            }
        }
    }
    Ok(segments
        .into_iter()
        .map(|parts| {
            let mut out = String::new();
            for p in parts {
                let starts_with_mark = p.chars().next().is_some_and(|c| ",.;:!?…—)”".contains(c));
                if !out.is_empty() && !starts_with_mark {
                    out.push(' ');
                }
                out.push_str(&p);
            }
            out
        })
        .filter(|s| !s.trim().is_empty())
        .collect())
}

/// The punctuation the reference pipeline cuts a long chunk after, the strongest first
/// (`waterfall_last`).
const WATERFALL: [&str; 3] = ["!.?…", ":;", ",—"];

/// Marks that stay with the punctuation before them when a chunk is cut.
const BUMPS: [char; 2] = [')', '”'];

/// `phonemes` cut into chunks of at most `budget` symbols.
///
/// A chunk ends after the last punctuation of the strongest class that leaves it within the
/// budget, else at the last space, else at the budget.
/// Nothing is dropped.
pub fn chunks(phonemes: &str, budget: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest: Vec<char> = phonemes.trim().chars().collect();
    while rest.len() > budget {
        let window = &rest[..=budget.min(rest.len() - 1)];
        let cut = WATERFALL
            .iter()
            .find_map(|class| {
                window[..budget]
                    .iter()
                    .rposition(|c| class.contains(*c))
                    .map(|i| {
                        let mut end = i + 1;
                        if end < budget && BUMPS.contains(&window[end]) {
                            end += 1;
                        }
                        end
                    })
            })
            .or_else(|| window.iter().rposition(|c| *c == ' ').filter(|&i| i > 0))
            .unwrap_or(budget);
        let head: String = rest[..cut].iter().collect();
        out.push(head.trim().to_string());
        rest = rest[cut..].to_vec();
        while rest.first() == Some(&' ') {
            rest.remove(0);
        }
    }
    let tail: String = rest.into_iter().collect();
    if !tail.trim().is_empty() {
        out.push(tail.trim().to_string());
    }
    out.retain(|c| !c.is_empty());
    out
}
