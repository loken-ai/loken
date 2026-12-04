//! The tensors of a StyleTTS2 checkpoint, read from its torch file and folded for inference.

use crate::tensor::layer::{BiLstm, Conv1d, Conv1dConfig, Linear, LstmWeights};
use crate::tensor::{Device, Error, Result, Tensor};
use std::collections::HashMap;

/// The checkpoint's tensors on the host, named `module.tensor` without a `module.` wrapper.
pub struct Weights {
    map: HashMap<String, Tensor>,
    /// The device the model's layers are built on.
    pub device: Device,
}

impl Weights {
    /// The tensors of the torch file at `path`, the layers to be built on `device`.
    ///
    /// The file holds one state dict per module.
    /// A state dict saved from a data-parallel wrapper names its tensors `module.x`.
    /// The wrapper is dropped from every name.
    pub fn read(path: &std::path::Path, device: &Device) -> Result<Self> {
        let path = path
            .to_str()
            .ok_or_else(|| Error(format!("styletts2: path {path:?} is not UTF-8")))?;
        let raw = crate::tensor::pth::read_pt(path)?;
        let map = raw
            .into_iter()
            .map(|(name, t)| {
                let name = match name.split_once('.') {
                    Some((top, rest)) => match rest.strip_prefix("module.") {
                        Some(inner) => format!("{top}.{inner}"),
                        None => name,
                    },
                    None => name,
                };
                (name, t)
            })
            .collect();
        Ok(Self {
            map,
            device: device.clone(),
        })
    }

    /// The weights of `map`, for a test that builds its own.
    #[cfg(test)]
    pub fn from_map(map: HashMap<String, Tensor>, device: &Device) -> Self {
        Self {
            map,
            device: device.clone(),
        }
    }

    /// Whether the checkpoint holds `name`.
    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    /// Whether the checkpoint holds a tensor whose name starts with `prefix`.
    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.map.keys().any(|k| k.starts_with(prefix))
    }

    /// How many tensors are named `{stem}.{i}.{leaf}` for `i` from 0 up.
    pub fn count(&self, stem: &str, leaf: &str) -> usize {
        (0..)
            .take_while(|i| self.has(&format!("{stem}.{i}.{leaf}")))
            .count()
    }

    /// The tensor `name` on the host.
    pub fn host(&self, name: &str) -> Result<&Tensor> {
        self.map
            .get(name)
            .ok_or_else(|| Error(format!("styletts2: the checkpoint has no `{name}`")))
    }

    /// The tensor `name` on the model's device.
    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.host(name)?.to_device(&self.device)
    }

    /// The bytes every tensor of the checkpoint takes in F32.
    pub fn bytes(&self) -> u64 {
        self.map.values().map(|t| 4 * t.elem_count() as u64).sum()
    }

    /// The weight of the layer at `prefix`, its weight norm folded in.
    ///
    /// Both forms PyTorch saves are read: `weight_g` and `weight_v`, and the parametrisation's
    /// `original0` and `original1`.
    /// A layer saved without weight norm gives its `weight`.
    /// The norm runs over every dimension but the first, the default of `weight_norm`.
    pub fn folded(&self, prefix: &str) -> Result<Tensor> {
        let pair = [
            (format!("{prefix}.weight_g"), format!("{prefix}.weight_v")),
            (
                format!("{prefix}.parametrizations.weight.original0"),
                format!("{prefix}.parametrizations.weight.original1"),
            ),
        ]
        .into_iter()
        .find(|(g, v)| self.has(g) && self.has(v));
        let Some((g, v)) = pair else {
            return self.get(&format!("{prefix}.weight"));
        };
        let v = self.host(&v)?;
        let g = self.host(&g)?.to_vec_f32();
        let dims = v.dims().to_vec();
        let rows = dims[0];
        if g.len() != rows {
            return Err(Error(format!(
                "styletts2: `{prefix}` has {} norms for {rows} rows",
                g.len()
            )));
        }
        // MEMORY: bounded by 1 weight of 1 layer.
        let mut w = v.to_vec_f32();
        let slab = w.len() / rows.max(1);
        for (o, row) in w.chunks_mut(slab.max(1)).enumerate() {
            let norm = row
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            let scale = (g[o] as f64 / norm) as f32;
            for x in row.iter_mut() {
                *x *= scale;
            }
        }
        Tensor::from_vec(w, dims, &self.device)
    }

    /// The convolution at `prefix`, its weight norm folded in, its bias when it has one.
    pub fn conv(&self, prefix: &str, cfg: Conv1dConfig) -> Result<Conv1d> {
        let bias = format!("{prefix}.bias");
        let bias = if self.has(&bias) {
            Some(self.get(&bias)?)
        } else {
            None
        };
        Ok(Conv1d::new(self.folded(prefix)?, bias, cfg))
    }

    /// The linear layer at `prefix`.
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        let bias = format!("{prefix}.bias");
        let bias = if self.has(&bias) {
            Some(self.get(&bias)?)
        } else {
            None
        };
        Linear::new(self.get(&format!("{prefix}.weight"))?, bias)
    }

    /// The bidirectional LSTM at `prefix`, as `nn.LSTM` saves it.
    pub fn lstm(&self, prefix: &str) -> Result<BiLstm> {
        let direction = |suffix: &str| -> Result<LstmWeights> {
            let t = |name: &str| -> Result<Tensor> {
                self.host(&format!("{prefix}.{name}_l0{suffix}")).cloned()
            };
            Ok(LstmWeights {
                w_ih: t("weight_ih")?,
                w_hh: t("weight_hh")?,
                b_ih: t("bias_ih")?,
                b_hh: t("bias_hh")?,
            })
        };
        BiLstm::new(direction("")?, direction("_reverse")?, &self.device)
    }
}
