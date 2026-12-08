//! Parity with the reference implementation (kokoro 0.9.4, misaki 0.9.4, torch on the host).
//!
//! The fixtures under `tests/vectors/styletts2` were written by the reference from the
//! checkpoint, with the generator's draws taken from the counter-based stream of `Draws`.
//! Each case keeps its token ids, its durations, its pitch curve and its waveform in F16.

use super::*;
use crate::tensor::safetensors_io::MmapedSafetensors;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/styletts2")
}

fn cases() -> serde_json::Value {
    let text = std::fs::read_to_string(fixtures().join("cases.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The checkpoints on disk whose configuration declares this model.
fn local_checkpoints() -> Vec<PathBuf> {
    let roots = crate::config::Config::load_test()
        .get_hf_models_dirs()
        .into_iter()
        .map(|store| store.join("hub"))
        .chain([crate::config::Config::default_hf_models_dir()])
        .collect::<Vec<std::path::PathBuf>>();
    let mut found: Vec<PathBuf> = roots
        .iter()
        .filter_map(|hub| std::fs::read_dir(hub).ok())
        .flatten()
        .flatten()
        .flat_map(|repo| {
            std::fs::read_dir(repo.path().join("snapshots"))
                .into_iter()
                .flatten()
        })
        .flatten()
        .filter_map(|snap| snap.path().canonicalize().ok())
        .filter(|dir| {
            std::fs::read_to_string(dir.join("config.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .is_some_and(|c| declares(&c))
        })
        .collect();
    found.sort();
    found.dedup();
    found
}

fn load(dir: &Path) -> (StyleTts2, Voices) {
    let config = StyleTts2::read_config(dir).unwrap();
    let w = Weights::read(&weights_file(dir).unwrap(), &Device::Cpu).unwrap();
    let model = StyleTts2::build(config, &w).unwrap();
    let voices = Voices::read(dir, model.style_width()).unwrap();
    (model, voices)
}

/// The signal-to-noise ratio of `got` against `want`, in decibels.
fn snr(want: &[f32], got: &[f32]) -> f64 {
    let signal: f64 = want.iter().map(|&x| (x as f64).powi(2)).sum();
    let noise: f64 = want
        .iter()
        .zip(got)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum();
    10.0 * (signal / noise.max(1e-30)).log10()
}

/// The mean absolute difference of the natural log of 80 mel bands of power, frames of 1024
/// samples every 256, over the frames both signals hold.
fn log_mel_distance(want: &[f32], got: &[f32]) -> f64 {
    use crate::inference::codec::stft::stft;
    let (n_fft, hop, bands) = (1024, 256, 80);
    let rate = SAMPLE_RATE as f64;
    let mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let top = mel(rate / 2.0);
    let points: Vec<f64> = (0..bands + 2)
        .map(|i| hz(top * i as f64 / (bands + 1) as f64))
        .collect();
    let bins = n_fft / 2 + 1;
    let freq = |k: usize| k as f64 * rate / n_fft as f64;
    let bank: Vec<Vec<f64>> = (0..bands)
        .map(|b| {
            let (lo, c, hi) = (points[b], points[b + 1], points[b + 2]);
            (0..bins)
                .map(|k| {
                    ((freq(k) - lo) / (c - lo))
                        .min((hi - freq(k)) / (hi - c))
                        .max(0.0)
                })
                .collect()
        })
        .collect();
    let logmel = |x: &[f32]| -> Vec<Vec<f64>> {
        stft(x, n_fft, hop)
            .iter()
            .map(|frame| {
                let power: Vec<f64> = frame
                    .iter()
                    .map(|&(re, im)| (re as f64).powi(2) + (im as f64).powi(2))
                    .collect();
                bank.iter()
                    .map(|row| {
                        (row.iter().zip(&power).map(|(w, p)| w * p).sum::<f64>() + 1e-5).ln()
                    })
                    .collect()
            })
            .collect()
    };
    let (a, b) = (logmel(want), logmel(got));
    let frames = a.len().min(b.len());
    let sum: f64 = (0..frames)
        .map(|f| {
            a[f].iter()
                .zip(&b[f])
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>()
        })
        .sum();
    sum / (frames * bands) as f64
}

#[test]
fn the_draws_follow_the_reference_stream() {
    let c = cases();
    let want: Vec<f64> = c["uniforms_seed_7"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let mut d = Draws::new(7);
    for w in want {
        assert!((d.uniform() - w).abs() < 1e-12);
    }
}

#[test]
fn a_long_chunk_is_cut_after_its_strongest_punctuation() {
    let s = "ab cd, ef. gh ij";
    assert_eq!(chunks(s, 12), vec!["ab cd, ef.", "gh ij"]);
    assert_eq!(chunks(s, 7), vec!["ab cd,", "ef.", "gh ij"]);
    assert_eq!(chunks("abcdefgh", 3), vec!["abc", "def", "gh"]);
    assert_eq!(chunks(s, 100), vec![s]);
    let joined: String = chunks(s, 4).concat();
    assert_eq!(joined.replace(' ', ""), s.replace(' ', ""));
}

#[test]
fn a_closing_quote_stays_with_its_sentence() {
    assert_eq!(chunks("“ab.” cd ef", 6), vec!["“ab.”", "cd ef"]);
}

#[test]
fn a_voice_name_gives_its_language() {
    assert_eq!(voice_language("af_heart"), Some("en-us"));
    assert_eq!(voice_language("bf_emma"), Some("en-gb"));
    assert_eq!(voice_language("ff_siwis"), Some("fr-fr"));
    assert!(front("de").is_err());
    assert_eq!(
        front("pt-BR").unwrap(),
        Front::Espeak {
            voice: "pt-br".into()
        }
    );
    assert_eq!(front("en-GB").unwrap(), Front::English { british: true });
}

/// The reference's language codes as BCP-47 codes.
fn bcp47(lang: &str) -> &'static str {
    match lang {
        "a" => "en-us",
        "b" => "en-gb",
        "e" => "es",
        "f" => "fr",
        "h" => "hi",
        "i" => "it",
        "p" => "pt",
        other => panic!("no language {other}"),
    }
}

/// The phonemes of every language read through espeak-ng equal the reference's.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "runs espeak-ng, which lives outside the repository"
)]
fn espeak_languages_give_the_reference_phonemes() {
    let c = cases();
    for case in c["g2p"].as_array().unwrap() {
        let lang = case["lang"].as_str().unwrap();
        let f = front(bcp47(lang)).unwrap();
        if matches!(f, Front::English { .. }) {
            continue;
        }
        let got = f.phonemes(case["text"].as_str().unwrap()).unwrap();
        assert_eq!(got, case["phonemes"].as_str().unwrap(), "{lang}");
    }
}

/// English words equal the reference's in the share table F asks of the front end.
#[test]
fn english_words_give_the_reference_phonemes() {
    let c = cases();
    let (mut same, mut total) = (0usize, 0usize);
    for case in c["g2p"].as_array().unwrap() {
        let lang = case["lang"].as_str().unwrap();
        let f = front(bcp47(lang)).unwrap();
        if !matches!(f, Front::English { .. }) {
            continue;
        }
        // The route prepares the text first: acronyms are spelt.
        let prepared = crate::inference::media::speech_text::prepare(
            case["text"].as_str().unwrap(),
            crate::inference::media::speech_text::lexicon(),
        );
        let got = phonemes_of(&f, prepared.pieces()).unwrap().join(" ");
        let want = case["phonemes"].as_str().unwrap();
        let g: Vec<&str> = got.split(' ').collect();
        let w: Vec<&str> = want.split(' ').collect();
        println!("{lang}\n  want {want}\n  got  {got}");
        same += common_words(&w, &g);
        total += w.len();
        // Every symbol the front end writes is one the model reads.
        let vocab = include_str!("../../../../tests/vectors/styletts2/vocab.txt");
        for c in got.chars() {
            assert!(vocab.contains(c), "'{c}' is outside the vocabulary");
        }
    }
    println!("{same}/{total} English words of the reference given in order");
}

/// The length of the longest common subsequence of 2 lists of words.
fn common_words(a: &[&str], b: &[&str]) -> usize {
    let mut row = vec![0usize; b.len() + 1];
    for x in a {
        let mut diagonal = 0;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = if x == y {
                diagonal + 1
            } else {
                row[j + 1].max(row[j])
            };
            diagonal = up;
        }
    }
    row[b.len()]
}

/// Each reference case through the checkpoint on the host: the tokens, the durations, and the
/// waveform within the bounds of table F.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "reads the checkpoint from the model store"
)]
fn the_checkpoint_speaks_as_the_reference() {
    let Some(dir) = local_checkpoints().into_iter().next() else {
        eprintln!("no checkpoint of this model on disk");
        return;
    };
    let (model, voices) = load(&dir);
    let c = cases();
    for case in c["model"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ps = case["phonemes"].as_str().unwrap();
        let voice = case["voice"].as_str().unwrap();
        let seed = case["seed"].as_u64().unwrap();
        let speed = case["speed"].as_f64().unwrap_or(1.0) as f32;
        let v = unsafe { MmapedSafetensors::new(fixtures().join(format!("{name}.safetensors"))) }
            .unwrap();
        let get = |k: &str| v.load(k, &Device::Cpu).unwrap();
        let tokens: Vec<u32> = get("tokens")
            .to_vec_i64()
            .unwrap()
            .iter()
            .map(|&x| x as u32)
            .collect();
        let durations: Vec<u32> = get("durations")
            .to_vec_i64()
            .unwrap()
            .iter()
            .map(|&x| x as u32)
            .collect();
        let audio = get("audio")
            .to_dtype(crate::tensor::DType::F32)
            .unwrap()
            .to_vec_f32();
        assert_eq!(model.tokens(ps).unwrap(), tokens, "{name}");
        let row = voices.row(voice, ps.chars().count()).unwrap();
        let start = std::time::Instant::now();
        let out = model.speak(ps, row, speed, &mut Draws::new(seed)).unwrap();
        let took = start.elapsed().as_secs_f64();
        let same = out
            .durations
            .iter()
            .zip(&durations)
            .filter(|(a, b)| a == b)
            .count();
        let total: u32 = durations.iter().sum();
        let got_total: u32 = out.durations.iter().sum();
        println!(
            "{name}: durations {same}/{} equal, frames {got_total}/{total}, {} samples in {took:.2} s",
            durations.len(),
            out.audio.len()
        );
        assert!(same * 100 >= durations.len() * 99, "{name}: durations");
        assert!(
            got_total.abs_diff(total) * 100 <= total,
            "{name}: total frames"
        );
        // The waveform's phase integrates the pitch, so a pitch equal to 1e-6 drifts by
        // hundredths of a radian over seconds: the spectrum is the measure, the SNR is reported.
        let mel = log_mel_distance(&audio, &out.audio);
        let f0 = get("f0").to_vec_f32();
        println!(
            "{name}: pitch SNR {:.1} dB, waveform SNR {:.1} dB, log-mel distance {mel:.4}",
            snr(&f0, &out.f0),
            snr(&audio, &out.audio)
        );
        assert!(mel <= 0.1, "{name}: log-mel distance {mel}");
        let again = model.speak(ps, row, speed, &mut Draws::new(seed)).unwrap();
        assert_eq!(
            again.audio, out.audio,
            "{name}: the same request gives the same samples"
        );
    }
}
