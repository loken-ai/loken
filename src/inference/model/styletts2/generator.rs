//! The iSTFTNet generator: a harmonic source drawn from the pitch curve, 2 upsampling stages
//! conditioned on the style, and an inverse STFT of the magnitude and phase it predicts.
//!
//! The source and both transforms run on the host in F32, as the reference computes them.
//! The convolutions run on the model's device.

use super::blocks::{leaky, ConvT, SnakeResBlock};
use super::weights::Weights;
use super::IstftConfig;
use crate::inference::codec::stft::{istft_polar, stft_polar};
use crate::tensor::layer::{Conv1d, Conv1dConfig};
use crate::tensor::{Error, Result, Tensor};

/// The sample rate the reference's source module is built for (`Generator` in istftnet.py).
pub const SAMPLE_RATE: u32 = 24_000;

/// The pitch above which a sample is voiced, in hertz (`voiced_threshod` of the reference).
const VOICED_HZ: f32 = 10.0;

/// The amplitude of the harmonics (`sine_amp` of the reference).
const SINE_AMP: f32 = 0.1;

/// The deviation of the noise added to a voiced sample (`noise_std` of the reference).
const NOISE_STD: f32 = 0.003;

/// The slope of the leaky ReLU before each upsampling stage of the reference.
const STAGE_SLOPE: f32 = 0.1;

/// The slope of the leaky ReLU before the output convolution, PyTorch's default.
const POST_SLOPE: f32 = 0.01;

/// The random draws of the generator, from a counter-based stream.
///
/// The draw `i` of seed `s` is splitmix64 of `s + i * golden`, so a stream is the same on
/// every machine and in the reference harness.
/// A uniform takes the high 24 bits.
/// A normal takes 2 uniforms through Box-Muller.
pub struct Draws {
    seed: u64,
    n: u64,
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

impl Draws {
    pub fn new(seed: u64) -> Self {
        Self { seed, n: 0 }
    }

    fn next(&mut self) -> u64 {
        self.n += 1;
        let mut z = self.seed.wrapping_add(self.n.wrapping_mul(GOLDEN));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 40) as f64 / (1u64 << 24) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

pub struct Generator {
    /// The weights and bias of the linear layer that merges the harmonics.
    merge: (Vec<f32>, f32),
    ups: Vec<ConvT>,
    noise_convs: Vec<Conv1d>,
    noise_res: Vec<SnakeResBlock>,
    resblocks: Vec<SnakeResBlock>,
    conv_post: Conv1d,
    n_fft: usize,
    hop: usize,
    /// Samples per frame of the pitch curve.
    upsample: usize,
}

impl Generator {
    pub fn load(w: &Weights, prefix: &str, cfg: &IstftConfig) -> Result<Self> {
        let merge_w = w
            .host(&format!("{prefix}.m_source.l_linear.weight"))?
            .to_vec_f32();
        let merge_b = w
            .host(&format!("{prefix}.m_source.l_linear.bias"))?
            .to_vec_f32();
        let stages = cfg.upsample_rates.len();
        let mut ups = Vec::with_capacity(stages);
        let mut noise_convs = Vec::with_capacity(stages);
        let mut noise_res = Vec::with_capacity(stages);
        let mut resblocks = Vec::new();
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(&cfg.upsample_kernel_sizes)
            .enumerate()
        {
            ups.push(ConvT::load(
                w,
                &format!("{prefix}.ups.{i}"),
                u,
                (k - u) / 2,
                0,
                1,
            )?);
            for (j, (&rk, dil)) in cfg
                .resblock_kernel_sizes
                .iter()
                .zip(&cfg.resblock_dilation_sizes)
                .enumerate()
            {
                let at = i * cfg.resblock_kernel_sizes.len() + j;
                resblocks.push(SnakeResBlock::load(
                    w,
                    &format!("{prefix}.resblocks.{at}"),
                    rk,
                    dil,
                )?);
            }
            // The source enters each stage at that stage's rate: a strided convolution while
            // stages remain after it, a pointwise one at the last.
            let nc = format!("{prefix}.noise_convs.{i}");
            let cfg_nc = if i + 1 < stages {
                let stride: usize = cfg.upsample_rates[i + 1..].iter().product();
                Conv1dConfig {
                    stride,
                    padding: stride.div_ceil(2),
                    ..Default::default()
                }
            } else {
                Conv1dConfig::default()
            };
            noise_convs.push(w.conv(&nc, cfg_nc)?);
            let nr = format!("{prefix}.noise_res.{i}");
            let nr_k = w
                .host(&format!("{nr}.convs1.0.weight_v"))
                .or_else(|_| w.host(&format!("{nr}.convs1.0.weight")))?
                .dims3()?
                .2;
            let nr_dil = &cfg.resblock_dilation_sizes[0];
            noise_res.push(SnakeResBlock::load(w, &nr, nr_k, nr_dil)?);
        }
        let post_k = w
            .host(&format!("{prefix}.conv_post.weight_v"))
            .or_else(|_| w.host(&format!("{prefix}.conv_post.weight")))?
            .dims3()?
            .2;
        Ok(Self {
            merge: (merge_w, merge_b.first().copied().unwrap_or(0.0)),
            ups,
            noise_convs,
            noise_res,
            resblocks,
            conv_post: w.conv(
                &format!("{prefix}.conv_post"),
                crate::tensor::layer::same_length_1d(post_k, 1),
            )?,
            n_fft: cfg.gen_istft_n_fft,
            hop: cfg.gen_istft_hop_size,
            upsample: cfg.upsample_rates.iter().product::<usize>() * cfg.gen_istft_hop_size,
        })
    }

    /// The waveform of `x` `[1, channels, frames]`, conditioned on `style` `[1, style]`, at
    /// the pitch `f0` given per frame.
    pub fn forward(
        &self,
        x: &Tensor,
        style: &Tensor,
        f0: &[f32],
        draws: &mut Draws,
    ) -> Result<Vec<f32>> {
        let source = self.source(f0, draws);
        let (mag, phase) = stft_polar(&source, self.n_fft, self.hop);
        let frames = mag.len() / (self.n_fft / 2 + 1);
        let mut har = mag;
        har.extend_from_slice(&phase);
        let har = Tensor::from_vec(har, vec![1, self.n_fft + 2, frames], &x.device())?;
        let kernels = self.resblocks.len() / self.ups.len();
        let mut x = x.clone();
        for i in 0..self.ups.len() {
            crate::inference::serve::cancel::scoped::bail()?;
            x = leaky(&x, STAGE_SLOPE)?;
            let s = self.noise_convs[i].forward(&har)?;
            let s = self.noise_res[i].forward(&s, style)?;
            x = self.ups[i].forward(&x)?;
            if i + 1 == self.ups.len() {
                // Reflection padding of 1 frame on the left.
                x = Tensor::cat(&[&x.narrow(2, 1, 1)?, &x], 2)?; // MEMORY: bounded by the frames of 1 chunk of the request.
            }
            x = x.add(&s)?;
            let mut sum: Option<Tensor> = None;
            for j in 0..kernels {
                let y = self.resblocks[i * kernels + j].forward(&x, style)?;
                sum = Some(match sum {
                    Some(acc) => acc.add(&y)?,
                    None => y,
                });
            }
            x = sum
                .ok_or_else(|| Error("styletts2: a stage without residual blocks".into()))?
                .affine(1.0 / kernels as f32, 0.0)?;
        }
        let x = self.conv_post.forward(&leaky(&x, POST_SLOPE)?)?;
        let bins = self.n_fft / 2 + 1;
        let spec = x.narrow(1, 0, bins)?.exp()?.to_vec_f32();
        let phase = x.narrow(1, bins, bins)?.sin()?.to_vec_f32();
        Ok(istft_polar(&spec, &phase, self.n_fft, self.hop))
    }

    /// The harmonic source at the sample rate: the pitch's harmonics with their noise, merged
    /// into one channel (`SourceModuleHnNSF`).
    ///
    /// The phase of each harmonic is integrated at the frame rate and interpolated back, as
    /// the reference does.
    pub fn source(&self, f0: &[f32], draws: &mut Draws) -> Vec<f32> {
        let harmonics = self.merge.0.len();
        let up = self.upsample;
        let frames = f0.len();
        let samples = frames * up;
        let rate = SAMPLE_RATE as f32;
        // The initial phase of every harmonic but the fundamental.
        // Only the first sample takes it, and the frame-rate integration below never reads
        // that sample: it is drawn to keep the stream in step with the reference.
        let mut initial: Vec<f32> = (0..harmonics).map(|_| draws.uniform() as f32).collect();
        initial[0] = 0.0;
        let rad = |j: usize, h: usize| -> f32 {
            let f = f0[j / up] * (h + 1) as f32 / rate;
            let r = f - f.floor();
            if j == 0 {
                r + initial[h]
            } else {
                r
            }
        };
        // Down to the frame rate by linear interpolation (`align_corners=False`).
        let down_scale = up as f32;
        // MEMORY: bounded by the frames of 1 chunk of the request.
        let mut phase = vec![0f32; frames * harmonics];
        // The running sum is kept in F64 and read in F32, as torch's host `cumsum` does.
        let mut cum = vec![0f64; harmonics];
        for i in 0..frames {
            let src = ((i as f32 + 0.5) * down_scale - 0.5).max(0.0);
            let i0 = src as usize;
            let lambda = src - i0 as f32;
            let i1 = (i0 + 1).min(samples - 1);
            for h in 0..harmonics {
                let v = (1.0 - lambda) * rad(i0, h) + lambda * rad(i1, h);
                cum[h] += v as f64;
                phase[i * harmonics + h] = cum[h] as f32 * 2.0 * std::f32::consts::PI * up as f32;
            }
        }
        // Back up to the sample rate, the harmonics merged.
        // The ratio is taken in F64 and read in F32, as torch's interpolation takes it.
        let up_scale = (1.0 / up as f64) as f32;
        let (w, b) = (&self.merge.0, self.merge.1);
        // MEMORY: bounded by the samples of 1 chunk of the request.
        let mut out = vec![0f32; samples];
        for (j, o) in out.iter_mut().enumerate() {
            let src = ((j as f32 + 0.5) * up_scale - 0.5).max(0.0);
            let i0 = src as usize;
            let lambda = src - i0 as f32;
            let i1 = (i0 + 1).min(frames - 1);
            let voiced = f0[j / up] > VOICED_HZ;
            let amp = if voiced { NOISE_STD } else { SINE_AMP / 3.0 };
            let mut acc = b;
            for h in 0..harmonics {
                let p =
                    (1.0 - lambda) * phase[i0 * harmonics + h] + lambda * phase[i1 * harmonics + h];
                let sine = p.sin() * SINE_AMP;
                let noise = amp * draws.normal() as f32;
                let s = if voiced { sine + noise } else { noise };
                acc += w[h] * s;
            }
            *o = acc.tanh();
        }
        out
    }
}
