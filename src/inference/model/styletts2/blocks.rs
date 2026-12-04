//! The style-conditioned blocks of StyleTTS2: adaptive instance norm, its residual blocks, and
//! the transposed convolutions that upsample them.
//!
//! Every activation is `[1, channels, frames]` on the model's device.
//! A style vector is `[1, style]` on the same device.

use super::weights::Weights;
use crate::tensor::layer::{Conv1d, Conv1dConfig, Linear};
use crate::tensor::{Result, Tensor};

/// The epsilon of `nn.InstanceNorm1d` and `nn.LayerNorm`, their PyTorch default.
pub const NORM_EPS: f32 = 1e-5;

/// The slope of the leaky ReLU of the reference's text encoder and residual blocks.
pub const BLOCK_SLOPE: f32 = 0.2;

/// `slope * x` below zero, `x` above.
pub fn leaky(x: &Tensor, slope: f32) -> Result<Tensor> {
    x.affine(slope, 0.0)?
        .add(&x.relu()?.affine(1.0 - slope, 0.0)?)
}

/// Instance norm whose scale and shift come from the style: `(1 + gamma) * norm(x) + beta`.
///
/// The norm carries no affine weights of its own in the checkpoint, so they are 1 and 0.
pub struct AdaIn {
    fc: Linear,
    channels: usize,
}

impl AdaIn {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let fc = w.linear(&format!("{prefix}.fc"))?;
        let channels = w.host(&format!("{prefix}.fc.bias"))?.elem_count() / 2;
        Ok(Self { fc, channels })
    }

    pub fn forward(&self, x: &Tensor, style: &Tensor) -> Result<Tensor> {
        let (gamma, beta) = scale_shift(&self.fc, style, self.channels)?;
        x.group_norm(self.channels, &gamma, &beta, NORM_EPS)
    }
}

/// `1 + gamma` and `beta`, each `[channels]`, from the style through `fc`.
pub fn scale_shift(fc: &Linear, style: &Tensor, channels: usize) -> Result<(Tensor, Tensor)> {
    let h = fc.forward(style)?.reshape(vec![2 * channels])?;
    let gamma = h.narrow(0, 0, channels)?.affine(1.0, 1.0)?;
    let beta = h.narrow(0, channels, channels)?.contiguous()?;
    Ok((gamma, beta))
}

/// A 1-D transposed convolution with its bias.
pub struct ConvT {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    padding: usize,
    output_padding: usize,
    groups: usize,
}

impl ConvT {
    pub fn load(
        w: &Weights,
        prefix: &str,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
    ) -> Result<Self> {
        let bias = format!("{prefix}.bias");
        Ok(Self {
            weight: w.folded(prefix)?,
            bias: if w.has(&bias) {
                Some(w.get(&bias)?)
            } else {
                None
            },
            stride,
            padding,
            output_padding,
            groups,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv_transpose1d(
            &self.weight,
            self.padding,
            self.output_padding,
            self.stride,
            1,
            self.groups,
        )?;
        match &self.bias {
            Some(b) => y.add_channel_bias(b),
            None => Ok(y),
        }
    }
}

/// `x` with each frame repeated twice, the nearest upsampling of the reference.
pub fn repeat_frames(x: &Tensor) -> Result<Tensor> {
    let (_, _, frames) = x.dims3()?;
    let ids: Vec<u32> = (0..2 * frames as u32).map(|i| i / 2).collect();
    let ids = Tensor::from_vec(ids, vec![2 * frames], &x.device())?;
    x.index_select(&ids, 2)
}

/// The residual block of the decoder and the prosody predictor (`AdainResBlk1d`).
///
/// The residual path: norm, leaky ReLU, an optional depthwise upsampling, a convolution, and
/// the same again.
/// The shortcut: the same upsampling by repetition, and a 1x1 convolution when the widths
/// differ.
/// The 2 are summed and scaled by `1 / sqrt(2)`.
pub struct AdaResBlock {
    norm1: AdaIn,
    norm2: AdaIn,
    conv1: Conv1d,
    conv2: Conv1d,
    shortcut: Option<Conv1d>,
    pool: Option<ConvT>,
}

impl AdaResBlock {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let same = Conv1dConfig {
            padding: 1,
            ..Default::default()
        };
        let shortcut = if w.has(&format!("{prefix}.conv1x1.weight_v"))
            || w.has(&format!("{prefix}.conv1x1.weight"))
            || w.has(&format!(
                "{prefix}.conv1x1.parametrizations.weight.original1"
            )) {
            Some(w.conv(&format!("{prefix}.conv1x1"), Conv1dConfig::default())?)
        } else {
            None
        };
        let pool_prefix = format!("{prefix}.pool");
        let pool = if w.has(&format!("{pool_prefix}.bias")) {
            let channels = w.host(&format!("{pool_prefix}.bias"))?.elem_count();
            Some(ConvT::load(w, &pool_prefix, 2, 1, 1, channels)?)
        } else {
            None
        };
        Ok(Self {
            norm1: AdaIn::load(w, &format!("{prefix}.norm1"))?,
            norm2: AdaIn::load(w, &format!("{prefix}.norm2"))?,
            conv1: w.conv(&format!("{prefix}.conv1"), same)?,
            conv2: w.conv(&format!("{prefix}.conv2"), same)?,
            shortcut,
            pool,
        })
    }

    /// Whether the block doubles the frames.
    pub fn upsamples(&self) -> bool {
        self.pool.is_some()
    }

    pub fn forward(&self, x: &Tensor, style: &Tensor) -> Result<Tensor> {
        let mut r = leaky(&self.norm1.forward(x, style)?, BLOCK_SLOPE)?;
        if let Some(pool) = &self.pool {
            r = pool.forward(&r)?;
        }
        let r = self.conv1.forward(&r)?;
        let r = leaky(&self.norm2.forward(&r, style)?, BLOCK_SLOPE)?;
        let r = self.conv2.forward(&r)?;
        let mut s = if self.pool.is_some() {
            repeat_frames(x)?
        } else {
            x.clone()
        };
        if let Some(c) = &self.shortcut {
            s = c.forward(&s)?;
        }
        r.add(&s)?.affine(std::f32::consts::FRAC_1_SQRT_2, 0.0)
    }
}

/// The residual block of the generator (`AdaINResBlock1`): 3 pairs of norm, Snake and
/// convolution, the first of each pair dilated.
pub struct SnakeResBlock {
    pairs: Vec<SnakePair>,
}

struct SnakePair {
    norm1: AdaIn,
    norm2: AdaIn,
    alpha1: (Tensor, Tensor),
    alpha2: (Tensor, Tensor),
    conv1: Conv1d,
    conv2: Conv1d,
}

impl SnakeResBlock {
    /// The block at `prefix`, of kernel `kernel` and dilations `dilations`.
    pub fn load(w: &Weights, prefix: &str, kernel: usize, dilations: &[usize]) -> Result<Self> {
        let alpha = |name: String| -> Result<(Tensor, Tensor)> {
            let a = w.host(&name)?.to_vec_f32();
            let inv: Vec<f32> = a.iter().map(|x| 1.0 / x).collect();
            let n = a.len();
            Ok((
                Tensor::from_vec(a, vec![n], &w.device)?,
                Tensor::from_vec(inv, vec![n], &w.device)?,
            ))
        };
        let pairs = dilations
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                Ok(SnakePair {
                    norm1: AdaIn::load(w, &format!("{prefix}.adain1.{i}"))?,
                    norm2: AdaIn::load(w, &format!("{prefix}.adain2.{i}"))?,
                    alpha1: alpha(format!("{prefix}.alpha1.{i}"))?,
                    alpha2: alpha(format!("{prefix}.alpha2.{i}"))?,
                    conv1: w.conv(
                        &format!("{prefix}.convs1.{i}"),
                        crate::tensor::layer::same_length_1d(kernel, d),
                    )?,
                    conv2: w.conv(
                        &format!("{prefix}.convs2.{i}"),
                        crate::tensor::layer::same_length_1d(kernel, 1),
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { pairs })
    }

    pub fn forward(&self, x: &Tensor, style: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for p in &self.pairs {
            let t = p.norm1.forward(&x, style)?;
            let t = t.snake1d(&p.alpha1.0, &p.alpha1.1)?;
            let t = p.conv1.forward(&t)?;
            let t = p.norm2.forward(&t, style)?;
            let t = t.snake1d(&p.alpha2.0, &p.alpha2.1)?;
            let t = p.conv2.forward(&t)?;
            x = t.add(&x)?;
        }
        Ok(x)
    }
}
