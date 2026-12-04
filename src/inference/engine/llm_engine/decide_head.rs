//! A decision head: the scoring a checkpoint carries in place of its options' tokens.
//!
//! The head reads hidden states after the model's final norm.
//! The query is the hidden state at the last token of a question's prompt.
//! Each option's key is the hidden state at the last token of the option's line.
//! Query and keys pass the head's LayerNorm, then each its own projection.
//! An option's logit is the dot product of its key and the query, over the square root of the
//! projections' width.
//! The logits are divided by the temperature of the question's kind.
//! Their softmax gives the probabilities.
//!
//! A checkpoint directory carries the head as a safetensors file of its own.
//! The file holds `norm`, `q` and `k`, each a weight and a bias.
//! The temperatures come from the checkpoint's JSON file that declares `temperature_by_kind`.

use super::decide::{DecisionKind, QuestionLayout};
use crate::tensor::{DType, Device};
use std::path::Path;

/// The tensors of a head file: the norm, the query projection, the key projection.
const HEAD_TENSORS: [&str; 6] = [
    "norm.weight",
    "norm.bias",
    "q.weight",
    "q.bias",
    "k.weight",
    "k.bias",
];

/// The key of a checkpoint's JSON file that holds a temperature per kind of question.
const TEMPERATURES_KEY: &str = "temperature_by_kind";

/// The epsilon of the head's LayerNorm.
/// The reference builds the norm without one, which takes torch's default.
const TORCH_LAYER_NORM_EPS: f64 = 1e-5;

/// The prompt a pointer head of the Strands decider was trained on, as its reference code
/// writes it in `prompting.py`.
///
/// A yes or no question lists `false` then `true`, each with the description the reference
/// gives it.
/// A score lists each level under its index, the level's text as its description.
/// A question without text keeps its empty line.
pub(crate) const STRANDS_DECIDER_PROMPT: QuestionLayout = QuestionLayout {
    kind_names: ["choice", "score", "noul"],
    yes_no_lines: [
        ("false", "the statement does not hold for this state", 1),
        ("true", "the statement holds for this state", 0),
    ],
    score_levels_indexed: true,
    description_mark: " \u{2014} ",
    keeps_empty_question: true,
};

/// One projection of the head: `rows` outputs over `cols` inputs, the weights row by row.
#[derive(Debug, Clone)]
struct Projection {
    weight: Vec<f32>,
    bias: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Projection {
    /// The outputs for the input `x`, `cols` values long.
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|r| {
                let row = &self.weight[r * self.cols..(r + 1) * self.cols];
                let dot: f64 = row.iter().zip(x).map(|(w, v)| f64::from(*w) * v).sum();
                dot + f64::from(self.bias[r])
            })
            .collect()
    }
}

/// A loaded checkpoint's decision head.
#[derive(Debug, Clone)]
pub(crate) struct DecisionHead {
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    query: Projection,
    key: Projection,
    /// The temperature of a choice, a score and a yes or no question, in that order.
    temperatures: [f64; 3],
    /// The longest prompt, state and question together, the checkpoint declares it reads.
    max_length: Option<usize>,
    /// How the head's questions are written.
    pub layout: QuestionLayout,
}

impl DecisionHead {
    /// The hidden width the head reads.
    pub fn hidden(&self) -> usize {
        self.query.cols
    }

    /// The width the head projects the query and the keys to.
    pub fn width(&self) -> usize {
        self.query.rows
    }

    /// The temperature the logits of a question of `kind` are divided by.
    pub fn temperature(&self, kind: DecisionKind) -> f64 {
        self.temperatures[kind_index(kind)]
    }

    /// The longest prompt the checkpoint declares it reads, `None` when it declares none.
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// `x` through the head's LayerNorm.
    fn normed(&self, x: &[f32]) -> Vec<f64> {
        let n = x.len().max(1) as f64;
        let mean = x.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
        let var = x
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let inv = 1.0 / (var + TORCH_LAYER_NORM_EPS).sqrt();
        x.iter()
            .zip(self.norm_weight.iter().zip(&self.norm_bias))
            .map(|(v, (w, b))| (f64::from(*v) - mean) * inv * f64::from(*w) + f64::from(*b))
            .collect()
    }

    /// The logit of each option, its key read from `options`, the query from `answer`.
    /// An error when a hidden state is not as wide as the head reads.
    pub fn logits(&self, answer: &[f32], options: &[Vec<f32>]) -> Result<Vec<f64>, String> {
        let hidden = self.hidden();
        if let Some(bad) = std::iter::once(answer)
            .chain(options.iter().map(Vec::as_slice))
            .find(|h| h.len() != hidden)
        {
            return Err(format!(
                "decision head: a hidden state of {} values, the head reads {hidden}",
                bad.len()
            ));
        }
        let query = self.query.apply(&self.normed(answer));
        let scale = 1.0 / (self.query.rows as f64).sqrt();
        Ok(options
            .iter()
            .map(|o| {
                let key = self.key.apply(&self.normed(o));
                key.iter().zip(&query).map(|(k, q)| k * q).sum::<f64>() * scale
            })
            .collect())
    }
}

/// The index of `kind` in a layout's kind names.
fn kind_index(kind: DecisionKind) -> usize {
    match kind {
        DecisionKind::Choice => 0,
        DecisionKind::Score => 1,
        DecisionKind::YesNo => 2,
    }
}

/// The files directly in `dir` whose name ends with `.{extension}`, sorted.
fn files_in(dir: &Path, extension: &str) -> Vec<std::path::PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<std::path::PathBuf> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == extension))
        .collect();
    out.sort();
    out
}

/// The values of `name` in `st` as F32, with its dimensions.
fn values_of(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    name: &str,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let t = st
        .load(name, &Device::Cpu)
        .map_err(|e| format!("decision head: {name}: {e}"))?;
    let dims = t.dims().to_vec();
    // MEMORY: bounded by 1 weight of the decision head.
    // CONVERSION: the head is a few small tensors read to host F32 once at load.
    let values = t
        .to_dtype(DType::F32)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| format!("decision head: {name}: {e}"))?;
    Ok((values, dims))
}

/// The head of the safetensors file at `path` when its tensors are those of a head, `None`
/// otherwise.
/// `hidden` is the model's hidden width.
fn read_head_file(
    path: &Path,
    hidden: usize,
) -> Result<Option<(Vec<f32>, Vec<f32>, Projection, Projection)>, String> {
    let st = unsafe { crate::tensor::safetensors::MmapedSafetensors::multi(&[path]) }
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let names = st.names();
    let is_head = names.iter().all(|n| HEAD_TENSORS.contains(n))
        && ["norm.weight", "q.weight", "k.weight"]
            .iter()
            .all(|n| names.contains(n));
    if !is_head {
        return Ok(None);
    }
    let bad = |what: String| Err(format!("{}: {what}", path.display()));
    let (norm_weight, norm_dims) = values_of(&st, "norm.weight")?;
    if norm_dims != [hidden] {
        return bad(format!(
            "the norm is {norm_dims:?} and the model's hidden width {hidden}"
        ));
    }
    let bias = |name: &str, n: usize| -> Result<Vec<f32>, String> {
        if !names.contains(&name) {
            return Ok(vec![0.0; n]);
        }
        let (values, dims) = values_of(&st, name)?;
        match dims == [n] {
            true => Ok(values),
            false => Err(format!("{}: {name} is {dims:?}, not [{n}]", path.display())),
        }
    };
    let norm_bias = bias("norm.bias", hidden)?;
    let projection = |stem: &str| -> Result<Projection, String> {
        let (weight, dims) = values_of(&st, &format!("{stem}.weight"))?;
        let [rows, cols] = dims[..] else {
            return Err(format!("{}: {stem}.weight is {dims:?}", path.display()));
        };
        if cols != hidden || rows == 0 {
            return Err(format!(
                "{}: {stem}.weight is {dims:?} on a hidden width of {hidden}",
                path.display()
            ));
        }
        Ok(Projection {
            weight,
            bias: bias(&format!("{stem}.bias"), rows)?,
            rows,
            cols,
        })
    };
    let (query, key) = (projection("q")?, projection("k")?);
    if query.rows != key.rows {
        return bad(format!(
            "q projects to {} and k to {}",
            query.rows, key.rows
        ));
    }
    Ok(Some((norm_weight, norm_bias, query, key)))
}

/// The temperatures and the longest prompt the JSON files directly in `dir` declare.
///
/// The file is the one that declares [`TEMPERATURES_KEY`].
/// A kind it does not name takes its `temperature`, else 1.
/// An error when it names a kind `layout` does not write, or when several files declare it.
fn read_calibration(
    dir: &Path,
    layout: &QuestionLayout,
) -> Result<([f64; 3], Option<usize>), String> {
    let mut found: Vec<(std::path::PathBuf, serde_json::Value)> = Vec::new();
    for path in files_in(dir, "json") {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if !text.contains(TEMPERATURES_KEY) {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        if value.get(TEMPERATURES_KEY).is_some_and(|v| v.is_object()) {
            found.push((path, value));
        }
    }
    let (path, config) = match found.len() {
        0 => return Ok(([1.0; 3], None)),
        1 => found.remove(0),
        n => {
            return Err(format!(
                "{}: {n} files declare `{TEMPERATURES_KEY}`",
                dir.display()
            ))
        }
    };
    let fallback = config
        .get("temperature")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let by_kind = config[TEMPERATURES_KEY]
        .as_object()
        .cloned()
        .unwrap_or_default();
    if let Some(unknown) = by_kind
        .keys()
        .find(|k| !layout.kind_names.contains(&k.as_str()))
    {
        return Err(format!(
            "{}: a temperature for `{unknown}`, a kind the head's prompt does not write ({:?})",
            path.display(),
            layout.kind_names
        ));
    }
    let mut temperatures = [fallback; 3];
    for (i, name) in layout.kind_names.iter().enumerate() {
        if let Some(t) = by_kind.get(*name).and_then(|v| v.as_f64()) {
            temperatures[i] = t;
        }
    }
    if let Some(t) = temperatures.iter().find(|t| !(t.is_finite() && **t > 0.0)) {
        return Err(format!("{}: a temperature of {t}", path.display()));
    }
    let max_length = config
        .get("max_length")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    Ok((temperatures, max_length))
}

/// The decision head the checkpoint directory `dir` carries, `None` when it carries none.
///
/// The head is the safetensors file directly in `dir` whose tensors are those of a head.
/// `hidden` is the model's hidden width, which the head must read.
/// An error when the file does not fit the model, or when several files hold a head.
pub(crate) fn read_decision_head(
    dir: &Path,
    hidden: usize,
) -> Result<Option<DecisionHead>, String> {
    let mut heads = Vec::new();
    for path in files_in(dir, "safetensors") {
        if let Some(head) = read_head_file(&path, hidden)? {
            heads.push(head);
        }
    }
    let (norm_weight, norm_bias, query, key) = match heads.len() {
        0 => return Ok(None),
        1 => heads.remove(0),
        n => return Err(format!("{}: {n} files hold a decision head", dir.display())),
    };
    let layout = STRANDS_DECIDER_PROMPT;
    let (temperatures, max_length) = read_calibration(dir, &layout)?;
    Ok(Some(DecisionHead {
        norm_weight,
        norm_bias,
        query,
        key,
        temperatures,
        max_length,
        layout,
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A head of width `width` over `hidden`, its values drawn from `seed`.
    pub(crate) fn head_tensors(
        hidden: usize,
        width: usize,
        seed: u32,
    ) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut seed = seed;
        let mut draw = |n: usize, around: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    around + ((seed >> 16) as f32 / 65536.0 - 0.5) * 0.5
                })
                .collect()
        };
        vec![
            ("norm.weight".into(), vec![hidden], draw(hidden, 1.0)),
            ("norm.bias".into(), vec![hidden], draw(hidden, 0.0)),
            (
                "q.weight".into(),
                vec![width, hidden],
                draw(width * hidden, 0.0),
            ),
            ("q.bias".into(), vec![width], draw(width, 0.0)),
            (
                "k.weight".into(),
                vec![width, hidden],
                draw(width * hidden, 0.0),
            ),
            ("k.bias".into(), vec![width], draw(width, 0.0)),
        ]
    }

    /// Writes `tensors` as F32 to the safetensors file `path`.
    pub(crate) fn write_f32(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
        use safetensors::tensor::TensorView;
        let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, shape, v)| {
                let b = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                (n.clone(), shape.clone(), b)
            })
            .collect();
        let views: Vec<(String, TensorView)> = bytes
            .iter()
            .map(|(n, shape, b)| {
                let view = TensorView::new(safetensors::Dtype::F32, shape.clone(), b).unwrap();
                (n.clone(), view)
            })
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = crate::test_dir(&format!("loken-decide-head-{tag}-{call}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A head file is found by its tensors whatever its name, with the temperatures its JSON file
    /// declares per kind and its fallback for the kinds it leaves out.
    #[test]
    fn a_head_is_read_with_its_temperatures() {
        let dir = scratch("read");
        write_f32(&dir.join("readout.safetensors"), &head_tensors(8, 4, 3));
        std::fs::write(
            dir.join("calibration.json"),
            r#"{"temperature": 0.5, "temperature_by_kind": {"noul": 2.0, "choice": 0.25}, "max_length": 64}"#,
        )
        .unwrap();
        std::fs::write(dir.join("config.json"), r#"{"hidden_size": 8}"#).unwrap();
        let head = read_decision_head(&dir, 8).unwrap().expect("a head");
        assert_eq!(head.hidden(), 8);
        assert_eq!(head.temperature(DecisionKind::YesNo), 2.0);
        assert_eq!(head.temperature(DecisionKind::Choice), 0.25);
        assert_eq!(head.temperature(DecisionKind::Score), 0.5);
        assert_eq!(head.max_length(), Some(64));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A directory without a head file has no head.
    /// A head that reads another hidden width, or a temperature for a kind the prompt does not
    /// write, is refused.
    #[test]
    fn a_head_that_does_not_fit_is_refused() {
        let dir = scratch("refuse");
        assert!(read_decision_head(&dir, 8).unwrap().is_none());
        write_f32(&dir.join("head.safetensors"), &head_tensors(8, 4, 3));
        assert!(read_decision_head(&dir, 16).is_err());
        std::fs::write(
            dir.join("calibration.json"),
            r#"{"temperature_by_kind": {"maybe": 2.0}}"#,
        )
        .unwrap();
        assert!(read_decision_head(&dir, 8).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The logits of the reference head of tensors `tensors`, computed term by term.
    ///
    /// The query is the LayerNorm of `answer` through `q`.
    /// Each key is the LayerNorm of an option's hidden state through `k`.
    /// A logit is the key's dot product with the query over the square root of their width.
    pub(crate) fn reference_logits(
        tensors: &[(String, Vec<usize>, Vec<f32>)],
        answer: &[f32],
        options: &[Vec<f32>],
    ) -> Vec<f64> {
        let get = |n: &str| tensors.iter().find(|t| t.0 == n).unwrap();
        let (width, hidden) = (get("q.weight").1[0], get("q.weight").1[1]);
        let (nw, nb) = (&get("norm.weight").2, &get("norm.bias").2);
        let norm = |x: &[f32]| -> Vec<f64> {
            let n = hidden as f64;
            let m = x.iter().map(|v| *v as f64).sum::<f64>() / n;
            let var = x.iter().map(|v| (*v as f64 - m).powi(2)).sum::<f64>() / n;
            (0..hidden)
                .map(|i| (x[i] as f64 - m) / (var + 1e-5).sqrt() * nw[i] as f64 + nb[i] as f64)
                .collect()
        };
        let project = |stem: &str, x: &[f64]| -> Vec<f64> {
            let w = &get(&format!("{stem}.weight")).2;
            let b = &get(&format!("{stem}.bias")).2;
            (0..width)
                .map(|r| {
                    (0..hidden)
                        .map(|c| w[r * hidden + c] as f64 * x[c])
                        .sum::<f64>()
                        + b[r] as f64
                })
                .collect()
        };
        let q = project("q", &norm(answer));
        options
            .iter()
            .map(|o| {
                let k = project("k", &norm(o));
                k.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / (width as f64).sqrt()
            })
            .collect()
    }

    /// The logits are the scaled dot products of the normed and projected keys with the normed
    /// and projected query, computed here term by term.
    #[test]
    fn the_logits_are_the_scaled_dot_products() {
        let dir = scratch("logits");
        let tensors = head_tensors(6, 3, 7);
        write_f32(&dir.join("head.safetensors"), &tensors);
        let head = read_decision_head(&dir, 6).unwrap().unwrap();
        let answer = vec![0.3, -1.2, 0.8, 2.0, -0.1, 0.5];
        let options = vec![
            vec![1.0, 0.0, -1.0, 0.5, 0.25, -0.75],
            vec![-0.4, 0.9, 0.1, -2.0, 1.5, 0.0],
        ];
        let want = reference_logits(&tensors, &answer, &options);
        let got = head.logits(&answer, &options).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-9, "{got:?} against {want:?}");
        }
        assert!(head.logits(&answer[..5], &options).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
