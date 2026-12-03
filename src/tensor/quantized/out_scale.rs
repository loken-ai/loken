//! The factors a product through a weight is multiplied by, stored beside the weight.
//!
//! A GGUF file may hold an F32 tensor `<stem>.scale` beside a weight `<stem>.weight`.
//! The product through the weight is the product through its blocks, each output multiplied by
//! its factor.
//! The factors are 1 for the whole weight, 1 per output row, 1 per expert of a stack, or 1 per
//! output row of each expert.

use super::*;

/// The factors of the outputs of a weight `[rows, cols]` or of a stack `[experts, rows, cols]`.
#[derive(Debug, Clone)]
pub struct OutScale {
    values: Arc<[f32]>,
    /// The rows of the weight, or of one expert of a stack.
    rows: usize,
    /// The distance between the factors of 2 consecutive experts, 0 when they share them.
    expert_stride: usize,
    /// The distance between the factors of 2 consecutive rows, 0 when they share one.
    row_stride: usize,
}

impl OutScale {
    /// The factors `values` of a weight of `dims`.
    ///
    /// A 2-D weight takes 1 value or 1 per row.
    /// A stack takes 1 value, 1 per expert, or 1 per row of each expert, the rows of an expert
    /// next to each other.
    pub fn new(values: Vec<f32>, dims: &[usize]) -> Result<Self> {
        let (experts, rows) = match dims {
            [rows, _] => (None, *rows),
            [experts, rows, _] => (Some(*experts), *rows),
            _ => {
                return Err(Error::msg(format!(
                    "an output scale for a weight of {dims:?}, which is no matrix or stack"
                )))
            }
        };
        let n = values.len();
        let (expert_stride, row_stride) = match experts {
            _ if n == 1 => (0, 0),
            None if n == rows => (0, 1),
            Some(e) if n == e => (1, 0),
            Some(e) if n == e * rows => (rows, 1),
            _ => {
                return Err(Error::msg(format!(
                    "{n} output scales fit no layout of a weight of {dims:?}"
                )))
            }
        };
        Ok(Self {
            values: values.into(),
            rows,
            expert_stride,
            row_stride,
        })
    }

    /// The factor of row `row` of expert `expert`; a 2-D weight is expert 0.
    pub fn at(&self, expert: usize, row: usize) -> f32 {
        self.values[expert * self.expert_stride + row * self.row_stride]
    }

    /// Whether every factor is 1, which leaves every product as the blocks give it.
    pub fn is_unit(&self) -> bool {
        self.values.iter().all(|&v| v == 1.0)
    }

    /// The factors of expert `expert` of a stack, as those of a 2-D weight.
    pub fn expert(&self, expert: usize) -> Self {
        let at = expert * self.expert_stride;
        let n = if self.row_stride == 0 { 1 } else { self.rows };
        Self {
            values: self.values[at..at + n].into(),
            rows: self.rows,
            expert_stride: 0,
            row_stride: self.row_stride,
        }
    }

    /// The factors of rows `from..from + n` of a 2-D weight, as those of a weight of `n` rows.
    pub fn rows(&self, from: usize, n: usize) -> Self {
        let values = match self.row_stride {
            0 => self.values.clone(),
            _ => self.values[from..from + n].into(),
        };
        Self {
            values,
            rows: n,
            expert_stride: 0,
            row_stride: self.row_stride,
        }
    }

    /// Each value of `out`, in rows of the `n` outputs of a 2-D weight, multiplied by its
    /// output's factor.
    pub fn apply_rows(&self, out: &mut [f32], n: usize) {
        match self.row_stride {
            0 => {
                let s = self.values[0];
                out.iter_mut().for_each(|v| *v *= s);
            }
            _ => {
                for row in out.chunks_mut(n.max(1)) {
                    row.iter_mut()
                        .zip(self.values.iter())
                        .for_each(|(v, s)| *v *= s);
                }
            }
        }
    }

    /// `y` `[.., n]`, the outputs of a 2-D weight, each multiplied by its factor.
    pub fn apply(&self, y: &Tensor) -> Result<Tensor> {
        match self.row_stride {
            0 => y.affine(self.values[0], 0.0),
            _ => {
                let f = Tensor::from_slice(&self.values[..], self.values.len(), &y.device())?
                    .to_dtype(y.dtype())?;
                y.broadcast_mul(&f)
            }
        }
    }

    /// The decoded values of a weight of `dims`, each multiplied by the factor of its row.
    pub fn apply_decoded(&self, values: &mut [f32], dims: &[usize]) {
        let cols = dims.last().copied().unwrap_or(1).max(1);
        let rows = self.rows.max(1);
        for (i, row) in values.chunks_mut(cols).enumerate() {
            let s = self.at(i / rows, i % rows);
            row.iter_mut().for_each(|v| *v *= s);
        }
    }

    /// The dense weight `t` of `[rows, cols]` or `[experts, rows, cols]`, each value multiplied
    /// by the factor of its row: the weight a product through it then gives without the factors.
    pub fn fold(&self, t: &Tensor) -> Result<Tensor> {
        let dims = t.dims().to_vec();
        // MEMORY: bounded by its input: 1 weight the loader decodes.
        let mut values = t
            .to_dtype(crate::tensor::DType::F32)?
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        self.apply_decoded(&mut values, &dims);
        Tensor::from_vec(values, dims, &Device::Cpu)?.to_device(&t.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_picks_the_layout_and_a_misfit_is_refused() {
        let one = OutScale::new(vec![2.0], &[3, 4]).unwrap();
        assert_eq!((one.at(0, 0), one.at(0, 2)), (2.0, 2.0));
        let rows = OutScale::new(vec![1.0, 2.0, 3.0], &[3, 4]).unwrap();
        assert_eq!(rows.at(0, 2), 3.0);
        let experts = OutScale::new(vec![1.0, 2.0], &[2, 3, 4]).unwrap();
        assert_eq!((experts.at(1, 0), experts.at(1, 2)), (2.0, 2.0));
        let both = OutScale::new((0..6).map(|v| v as f32).collect(), &[2, 3, 4]).unwrap();
        assert_eq!((both.at(1, 0), both.at(1, 2)), (3.0, 5.0));
        assert_eq!(both.expert(1).at(0, 1), 4.0);
        assert!(OutScale::new(vec![1.0, 2.0], &[3, 4]).is_err());
        assert!(OutScale::new(vec![1.0; 5], &[2, 3, 4]).is_err());
    }

    #[test]
    fn rows_of_outputs_take_the_factor_of_their_column() {
        let s = OutScale::new(vec![1.0, 10.0], &[2, 4]).unwrap();
        let mut out = vec![1.0, 1.0, 2.0, 2.0];
        s.apply_rows(&mut out, 2);
        assert_eq!(out, vec![1.0, 10.0, 2.0, 20.0]);
        assert_eq!(s.rows(1, 1).at(0, 0), 10.0);
        let mut decoded = vec![1.0; 8];
        s.apply_decoded(&mut decoded, &[2, 4]);
        assert_eq!(decoded, vec![1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0]);
    }
}
