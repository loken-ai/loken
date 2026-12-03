//! The multi-vector output of a checkpoint: one vector per token, scored against another
//! input's vectors by late interaction.
//!
//! The checkpoint's files say whether it is multi-vector:
//! - a GGUF file declares `{arch}.pooling_type` 0, or declares no pooling and holds a
//!   `dense_2` projection, as llama.cpp converts a ColBERT checkpoint;
//! - a sentence-transformers directory lists a `Dense` module and no `Pooling` module in
//!   `modules.json`, as PyLate saves a ColBERT checkpoint;
//! - a safetensors checkpoint holds a top-level projection named as ColBERT (`linear`,
//!   `colbert_linear`) or ColPali (`custom_text_proj`, `embedding_proj_layer`) names it.
//!
//! Each token's final hidden state goes through the projection, then is L2-normalised.

use super::l2_normalize;
use crate::inference::model::reranker::head::{read_layers, Linear};
use std::path::Path;

/// The projection of a GGUF file, in order.
pub const GGUF_LAYERS: [(&str, bool); 2] = [("dense_2", false), ("dense_3", false)];

/// The top-level projections of a safetensors checkpoint, each one linear layer.
pub const SAFETENSORS_PROJECTIONS: [&str; 4] = [
    "linear",
    "colbert_linear",
    "custom_text_proj",
    "embedding_proj_layer",
];

/// The `modules.json` types of a sentence-transformers projection.
const DENSE_MODULES: [&str; 3] = [
    "sentence_transformers.models.Dense",
    "sentence_transformers.base.modules.dense.Dense",
    "pylate.models.Dense.Dense",
];

/// The weight names a `Dense` module folder stores its layer under, in the order read.
const DENSE_STEMS: [&str; 3] = ["linear", "", "dense"];

/// A multi-vector model's output head.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MultiVector {
    /// The projection, in order.
    /// Empty when the hidden states are the vectors.
    pub layers: Vec<Linear>,
    /// The text put before a query, from `config_sentence_transformers.json`.
    pub query_prefix: Option<String>,
    /// The text put before a document, from `config_sentence_transformers.json`.
    pub document_prefix: Option<String>,
}

impl MultiVector {
    /// The hidden size the projection reads, `None` without a projection.
    pub fn hidden(&self) -> Option<usize> {
        self.layers.first().map(|l| l.cols)
    }

    /// The vector of one token's final hidden state: projected, then L2-normalised.
    pub fn vector(&self, hidden: &[f32]) -> Vec<f32> {
        let mut v = self
            .layers
            .iter()
            .fold(hidden.to_vec(), |x, layer| layer.apply(&x));
        l2_normalize(&mut v);
        v
    }

    /// `text` as the model reads a query.
    pub fn query(&self, text: &str) -> String {
        prefixed(self.query_prefix.as_deref(), text)
    }

    /// `text` as the model reads a document.
    pub fn document(&self, text: &str) -> String {
        prefixed(self.document_prefix.as_deref(), text)
    }
}

/// `text` after `prefix`, when there is one.
fn prefixed(prefix: Option<&str>, text: &str) -> String {
    match prefix {
        Some(p) => format!("{p}{text}"),
        None => text.to_string(),
    }
}

/// Whether a GGUF file is multi-vector.
///
/// `pooling` is its `{arch}.pooling_type`, `None` when absent.
/// `projected` is true when it holds a `dense_2` projection.
/// Pooling 0 is llama.cpp's `NONE`: the file gives one vector per token.
pub fn gguf_is_multi_vector(pooling: Option<u64>, projected: bool) -> bool {
    match pooling {
        Some(0) => true,
        None => projected,
        Some(_) => false,
    }
}

/// The head of a GGUF file, `None` when it is not multi-vector.
///
/// `fetch` gives a tensor's values as f32 with its dimensions, `None` when absent.
pub fn read_gguf(
    pooling: Option<u64>,
    fetch: &dyn Fn(&str) -> Option<(Vec<f32>, Vec<usize>)>,
) -> Option<MultiVector> {
    let layers = read_layers(&GGUF_LAYERS, fetch);
    gguf_is_multi_vector(pooling, layers.is_some()).then(|| MultiVector {
        layers: layers.unwrap_or_default(),
        ..MultiVector::default()
    })
}

/// One module of a `modules.json`.
#[derive(Debug, serde::Deserialize)]
struct Module {
    #[serde(default)]
    path: String,
    #[serde(rename = "type")]
    kind: String,
}

/// The head of the safetensors checkpoint in `dir`, `None` when it is not multi-vector.
///
/// `fetch` reads a tensor of the checkpoint's own weights.
/// A `modules.json` with a `Pooling` module makes a single-vector model.
/// A `modules.json` with `Dense` modules and no `Pooling` module gives their layers.
/// Otherwise the first projection of [`SAFETENSORS_PROJECTIONS`] the weights hold is the head.
pub fn read_safetensors(
    dir: &Path,
    fetch: &dyn Fn(&str) -> Option<(Vec<f32>, Vec<usize>)>,
) -> Result<Option<MultiVector>, String> {
    let modules: Vec<Module> = match std::fs::read_to_string(dir.join("modules.json")) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("modules.json: {e}"))?,
        Err(_) => Vec::new(),
    };
    if modules.iter().any(|m| m.kind.ends_with("Pooling")) {
        return Ok(None);
    }
    let dense: Vec<&Module> = modules
        .iter()
        .filter(|m| DENSE_MODULES.contains(&m.kind.as_str()))
        .collect();
    let layers = if dense.is_empty() {
        let found = SAFETENSORS_PROJECTIONS
            .iter()
            .find_map(|stem| read_layers(&[(stem, false)], fetch));
        match found {
            Some(layers) => layers,
            None => return Ok(None),
        }
    } else {
        let mut layers = Vec::with_capacity(dense.len());
        for m in dense {
            layers.push(read_dense(&dir.join(&m.path))?);
        }
        if layers.windows(2).any(|w| w[0].rows != w[1].cols) {
            return Err("the Dense modules do not chain".into());
        }
        layers
    };
    let config: Option<serde_json::Value> =
        std::fs::read_to_string(dir.join("config_sentence_transformers.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok());
    let prefix = |key: &str| {
        config
            .as_ref()
            .and_then(|c| c.get(key))
            .and_then(serde_json::Value::as_str)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
    };
    Ok(Some(MultiVector {
        layers,
        query_prefix: prefix("query_prefix"),
        document_prefix: prefix("document_prefix"),
    }))
}

/// The layer of a sentence-transformers `Dense` module folder.
///
/// The folder holds `config.json` and `model.safetensors`.
/// The activation is the identity or tanh.
fn read_dense(folder: &Path) -> Result<Linear, String> {
    let name = folder.display();
    let config: serde_json::Value = std::fs::read_to_string(folder.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{name}: no readable config.json"))?;
    let activation = config
        .get("activation_function")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let tanh = match activation.rsplit('.').next().unwrap_or("") {
        "" | "Identity" => false,
        "Tanh" => true,
        other => return Err(format!("{name}: activation {other} is not served")),
    };
    let st = unsafe {
        crate::tensor::safetensors_io::MmapedSafetensors::new(folder.join("model.safetensors"))
    }
    .map_err(|e| format!("{name}: {e}"))?;
    let names = st.names();
    let fetch = |n: &str| -> Option<(Vec<f32>, Vec<usize>)> {
        if !names.contains(&n) {
            return None;
        }
        let t = st.load(n, &crate::tensor::Device::Cpu).ok()?;
        let dims = t.dims().to_vec();
        // MEMORY: bounded by 1 weight: the projection head.
        let v = t
            .to_dtype(crate::tensor::DType::F32)
            .ok()?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        Some((v, dims))
    };
    let stemmed = |stem: &str, part: &str| match stem {
        "" => part.to_string(),
        s => format!("{s}.{part}"),
    };
    for stem in DENSE_STEMS {
        let Some((weight, dims)) = fetch(&stemmed(stem, "weight")) else {
            continue;
        };
        let [rows, cols] = dims[..] else {
            return Err(format!("{name}: the weight is not a matrix"));
        };
        let bias = fetch(&stemmed(stem, "bias")).map(|(b, _)| b);
        if bias.as_ref().is_some_and(|b| b.len() != rows) {
            return Err(format!("{name}: the bias does not match the weight"));
        }
        return Ok(Linear {
            weight,
            bias,
            rows,
            cols,
            tanh,
        });
    }
    Err(format!("{name}: no weight in model.safetensors"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fetch over `(name, values, dims)` triples.
    fn fetch_of(
        tensors: Vec<(String, Vec<f32>, Vec<usize>)>,
    ) -> impl Fn(&str) -> Option<(Vec<f32>, Vec<usize>)> {
        move |n: &str| {
            tensors
                .iter()
                .find(|(name, _, _)| *name == n)
                .map(|(_, v, d)| (v.clone(), d.clone()))
        }
    }

    /// A 2 by 3 projection that keeps the first 2 values.
    fn keep_two() -> (Vec<f32>, Vec<usize>) {
        (vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], vec![2, 3])
    }

    #[test]
    fn a_gguf_is_multi_vector_without_pooling_and_with_a_projection() {
        assert!(gguf_is_multi_vector(None, true));
        assert!(gguf_is_multi_vector(Some(0), false));
        assert!(gguf_is_multi_vector(Some(0), true));
        assert!(!gguf_is_multi_vector(None, false));
        assert!(!gguf_is_multi_vector(Some(1), true));
        assert!(!gguf_is_multi_vector(Some(3), false));
    }

    #[test]
    fn a_gguf_head_reads_dense_2() {
        let (w, d) = keep_two();
        let fetch = fetch_of(vec![("dense_2.weight".into(), w, d)]);
        let head = read_gguf(None, &fetch).unwrap();
        assert_eq!(head.hidden(), Some(3));
        assert_eq!(head.vector(&[3.0, 4.0, 9.0]), vec![0.6, 0.8]);
        assert!(read_gguf(Some(1), &fetch).is_none());
        let none = fetch_of(vec![]);
        assert!(read_gguf(None, &none).is_none());
        let identity = read_gguf(Some(0), &none).unwrap();
        assert!(identity.layers.is_empty());
        assert_eq!(identity.vector(&[3.0, 4.0]), vec![0.6, 0.8]);
    }

    /// Each projection name a ColBERT or ColPali checkpoint uses makes it multi-vector.
    #[test]
    fn a_safetensors_projection_is_found_by_its_name() {
        let dir = crate::test_dir("loken-multi-vector-names");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for stem in SAFETENSORS_PROJECTIONS {
            let (w, d) = keep_two();
            let fetch = fetch_of(vec![(format!("{stem}.weight"), w, d)]);
            let head = read_safetensors(&dir, &fetch).unwrap().unwrap();
            assert_eq!(head.layers.len(), 1, "{stem}");
        }
        let fetch = fetch_of(vec![("lm_head.weight".into(), vec![0.0; 6], vec![2, 3])]);
        assert!(read_safetensors(&dir, &fetch).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sentence-transformers directory with a `Dense` module and no `Pooling` module reads the
    /// module's layer and the prefixes; one with a `Pooling` module is single-vector.
    #[test]
    fn a_dense_module_without_pooling_is_multi_vector() {
        use safetensors::tensor::TensorView;
        let dir = crate::test_dir("loken-multi-vector-dense");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("1_Dense")).unwrap();
        let modules = serde_json::json!([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Dense", "type": "pylate.models.Dense.Dense"},
        ]);
        std::fs::write(dir.join("modules.json"), modules.to_string()).unwrap();
        let dense = serde_json::json!({"in_features": 3, "out_features": 2, "bias": false,
            "activation_function": "torch.nn.modules.linear.Identity"});
        std::fs::write(dir.join("1_Dense/config.json"), dense.to_string()).unwrap();
        let (w, _) = keep_two();
        let bytes: Vec<u8> = w.iter().flat_map(|f| f.to_le_bytes()).collect();
        let view = TensorView::new(safetensors::Dtype::F32, vec![2, 3], &bytes).unwrap();
        let out = safetensors::serialize([("linear.weight", view)], None).unwrap();
        std::fs::write(dir.join("1_Dense/model.safetensors"), out).unwrap();
        let st = serde_json::json!({"query_prefix": "[Q] ", "document_prefix": "[D] "});
        std::fs::write(
            dir.join("config_sentence_transformers.json"),
            st.to_string(),
        )
        .unwrap();

        let none = fetch_of(vec![]);
        let head = read_safetensors(&dir, &none).unwrap().unwrap();
        assert_eq!(head.vector(&[3.0, 4.0, 9.0]), vec![0.6, 0.8]);
        assert_eq!(head.query("cats"), "[Q] cats");
        assert_eq!(head.document("cats"), "[D] cats");

        let pooled = serde_json::json!([
            {"idx": 0, "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "path": "1_Dense", "type": "sentence_transformers.models.Dense"},
        ]);
        std::fs::write(dir.join("modules.json"), pooled.to_string()).unwrap();
        assert!(read_safetensors(&dir, &none).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_head_without_prefixes_reads_the_text_as_given() {
        let head = MultiVector::default();
        assert_eq!(head.query("q"), "q");
        assert_eq!(head.document("d"), "d");
        assert_eq!(head.hidden(), None);
    }
}
