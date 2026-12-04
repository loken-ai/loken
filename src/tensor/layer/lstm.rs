//! A bidirectional LSTM of one layer, in the gate order and bias layout PyTorch stores.
//!
//! The input projection of every step and both directions is one matrix product on the
//! device the input sits on.
//! The recurrence runs on the host in F32, both directions at once.
//! Each step of a direction reads the projection of its own position and its previous state.

use super::{Linear, Result, Tensor};
use crate::tensor::{Device, Error};

/// One direction: the recurrent weight `[4 * hidden, hidden]` and the 2 biases summed.
#[derive(Clone, Debug)]
struct Direction {
    /// Row-major `[4 * hidden, hidden]`, gates in the order input, forget, cell, output.
    w_hh: Vec<f32>,
    /// `bias_ih + bias_hh`, `[4 * hidden]`.
    bias: Vec<f32>,
}

/// A bidirectional LSTM layer read from the tensors `nn.LSTM(bidirectional=True)` saves.
#[derive(Clone, Debug)]
pub struct BiLstm {
    /// Both input projections side by side: `[in, 8 * hidden]`, forward then reverse.
    input: Linear,
    forward: Direction,
    reverse: Direction,
    hidden: usize,
}

/// The tensors of one direction, as `nn.LSTM` names them without the `_reverse` suffix.
pub struct LstmWeights {
    pub w_ih: Tensor,
    pub w_hh: Tensor,
    pub b_ih: Tensor,
    pub b_hh: Tensor,
}

impl BiLstm {
    /// The layer from both directions' tensors, its input projection held on `device`.
    pub fn new(forward: LstmWeights, reverse: LstmWeights, device: &Device) -> Result<Self> {
        let (gates, inp) = forward.w_ih.dims2()?;
        let hidden = gates / 4;
        if gates != 4 * hidden || reverse.w_ih.dims2()? != (gates, inp) {
            return Err(Error(format!(
                "lstm: input weights {:?} and {:?} are not 2 directions of 4 gates",
                forward.w_ih.dims(),
                reverse.w_ih.dims()
            )));
        }
        let direction = |w: &LstmWeights| -> Result<Direction> {
            if w.w_hh.dims2()? != (gates, hidden) {
                return Err(Error(format!(
                    "lstm: recurrent weight {:?} is not [{gates}, {hidden}]",
                    w.w_hh.dims()
                )));
            }
            let b_ih = w.b_ih.to_vec_f32();
            let b_hh = w.b_hh.to_vec_f32();
            if b_ih.len() != gates || b_hh.len() != gates {
                return Err(Error(format!("lstm: biases are not [{gates}]")));
            }
            Ok(Direction {
                // MEMORY: bounded by 1 weight of 1 layer.
                w_hh: w.w_hh.to_vec_f32(),
                bias: b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect(),
            })
        };
        let both = Tensor::cat(&[&forward.w_ih, &reverse.w_ih], 0)?; // MEMORY: bounded by 1 weight of 1 layer.
        Ok(Self {
            input: Linear::new(both.to_device(device)?, None)?,
            forward: direction(&forward)?,
            reverse: direction(&reverse)?,
            hidden,
        })
    }

    /// The width of one direction's output.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// `[steps, in]` to `[steps, 2 * hidden]`: the forward direction's outputs then the
    /// reverse direction's, on the input's device.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (steps, _) = x.dims2()?;
        let h = self.hidden;
        // MEMORY: bounded by the rows of 1 chunk of the request.
        let projected = self.input.forward(x)?.to_vec_f32();
        // MEMORY: bounded by the rows of 1 chunk of the request.
        let mut out = vec![0f32; steps * 2 * h];
        let (fwd, rev) = rayon::join(
            || run(&self.forward, &projected, steps, h, 0, false),
            || run(&self.reverse, &projected, steps, h, 4 * h, true),
        );
        for t in 0..steps {
            out[t * 2 * h..][..h].copy_from_slice(&fwd[t * h..][..h]);
            out[t * 2 * h + h..][..h].copy_from_slice(&rev[t * h..][..h]);
        }
        Tensor::from_vec(out, vec![steps, 2 * h], &x.device())
    }
}

/// The outputs `[steps, hidden]` of one direction.
///
/// `projected` is `[steps, 8 * hidden]` and this direction's gates start at column `at`.
/// The reverse direction walks the steps from the last one.
fn run(
    d: &Direction,
    projected: &[f32],
    steps: usize,
    h: usize,
    at: usize,
    reverse: bool,
) -> Vec<f32> {
    let mut hs = vec![0f32; h];
    let mut cs = vec![0f32; h];
    let mut gates = vec![0f32; 4 * h];
    // MEMORY: bounded by the rows of 1 chunk of the request.
    let mut out = vec![0f32; steps * h];
    for i in 0..steps {
        let t = if reverse { steps - 1 - i } else { i };
        let xp = &projected[t * 8 * h + at..][..4 * h];
        for (g, gate) in gates.iter_mut().enumerate() {
            let row = &d.w_hh[g * h..][..h];
            *gate = xp[g] + d.bias[g] + dot(row, &hs);
        }
        for j in 0..h {
            let input = sigmoid(gates[j]);
            let forget = sigmoid(gates[h + j]);
            let cell = gates[2 * h + j].tanh();
            let output = sigmoid(gates[3 * h + j]);
            cs[j] = forget * cs[j] + input * cell;
            hs[j] = output * cs[j].tanh();
        }
        out[t * h..][..h].copy_from_slice(&hs);
    }
    out
}

/// The dot product of 2 rows, summed in 8 lanes.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for k in 0..8 {
            lanes[k] += x[k] * y[k];
        }
    }
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    lanes.iter().sum::<f32>() + tail
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A direction run step by step against the gate equations written out.
    #[test]
    fn one_step_follows_the_gate_equations() {
        let h = 2;
        let w = |v: Vec<f32>, s: Vec<usize>| Tensor::from_vec(v, s, &Device::Cpu).unwrap();
        let weights = |sign: f32| LstmWeights {
            w_ih: w((0..8).map(|i| sign * 0.1 * i as f32).collect(), vec![8, 1]),
            w_hh: w((0..16).map(|i| 0.05 * i as f32 - 0.3).collect(), vec![8, 2]),
            b_ih: w(vec![0.1; 8], vec![8]),
            b_hh: w(vec![-0.05; 8], vec![8]),
        };
        let lstm = BiLstm::new(weights(1.0), weights(-1.0), &Device::Cpu).unwrap();
        let x = w(vec![1.0, -2.0], vec![2, 1]);
        let y = lstm.forward(&x).unwrap().to_vec_f32();
        // The forward direction at step 0 starts from a zero state.
        let gate = |g: usize, x: f32| 0.1 * g as f32 * x + 0.05;
        let mut expect = Vec::new();
        for j in 0..h {
            let i = sigmoid(gate(j, 1.0));
            let c = gate(2 * h + j, 1.0).tanh() * i;
            let o = sigmoid(gate(3 * h + j, 1.0));
            expect.push(o * c.tanh());
        }
        for j in 0..h {
            assert!((y[j] - expect[j]).abs() < 1e-6, "{} != {}", y[j], expect[j]);
        }
        assert_eq!(y.len(), 2 * 2 * h);
    }
}
