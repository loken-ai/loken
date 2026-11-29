//! Which kernel serves a few activation rows over a quantised weight on a card.
//!
//! 3 kernels serve 2 rows up to [`MMVQ_PLAIN_BATCH`] rows:
//! - the plain mat-vec kernels, which read the weight once for all the rows of a launch;
//! - the decode-order mat-vec kernels, which also read it once and sum each row as a one-row
//!   call does;
//! - the tiled GEMM, which reuses each loaded weight tile across a tile of rows.
//!
//! The fastest depends on the card, the format and the shape.
//! Each weight shape times the 3 at every row count of that range on its first call there, and
//! keeps the fastest for every row count.
//!
//! At the `reference` level the decode-order kernels serve every row count they are built for,
//! on every card: each row then has the bits of its one-row call.

use super::*;
use crate::tensor::choice::{fixed_order, timings, Remembered};
use crate::tensor::cuda::MMVQ_PLAIN_BATCH;

/// A weight shape on a card: the card's ordinal, the format, the rows and the row length.
type Shape = (usize, GgmlDType, usize, usize);

/// The kernels a weight shape gives each row count: bit `r` stands for `r` rows.
#[derive(Clone, Copy, Debug)]
struct Choice {
    /// The row counts the mat-vec kernels serve.
    matvec: u32,
    /// The row counts the decode-order mat-vec kernels serve, among those.
    ordered: u32,
}

impl crate::tensor::choice::Kept for Choice {
    fn encode(&self) -> String {
        format!("{} {}", self.matvec, self.ordered)
    }
    fn decode(text: &str) -> Option<Self> {
        let (matvec, ordered) = text.split_once(' ')?;
        Some(Self {
            matvec: matvec.parse().ok()?,
            ordered: ordered.parse().ok()?,
        })
    }
}

/// Every row count the mat-vec kernels are built for.
const ALL_MATVEC: u32 = (1 << (MMVQ_PLAIN_BATCH + 1)) - 2;

/// The choice of a shape the tiled GEMM does not take: the plain mat-vec kernels for every row
/// count.
const PLAIN: Choice = Choice {
    matvec: ALL_MATVEC,
    ordered: 0,
};

/// The choice measured for each weight shape.
fn chosen() -> &'static Remembered<Shape, Choice> {
    static CHOSEN: std::sync::OnceLock<Remembered<Shape, Choice>> = std::sync::OnceLock::new();
    CHOSEN.get_or_init(Remembered::default)
}

impl QKernelMatMul {
    /// Whether `rows` activation rows over this weight take the mat-vec kernels.
    /// A weight the tiled GEMM cannot serve takes them up to [`MMVQ_PLAIN_BATCH`] rows.
    /// So does a shape not timed yet, on a call made while a graph records.
    pub(super) fn matvec_serves(
        &self,
        qdev: &std::sync::Arc<crate::tensor::cuda::CudaDevice>,
        rows: usize,
    ) -> bool {
        if rows == 0 || rows > MMVQ_PLAIN_BATCH {
            return false;
        }
        if rows == 1 || fixed_order() || !self.mmq_serves(qdev.ordinal()) {
            return true;
        }
        let shape = (qdev.ordinal(), self.dtype, self.n, self.k);
        let id = crate::tensor::cuda::pick_identity(qdev);
        let choice = crate::tensor::choice::kept(
            chosen(),
            &shape,
            (
                "quantised product of 2 to 8 rows",
                &id,
                &format!("{:?} {}x{}", self.dtype, self.n, self.k),
            ),
            || self.measure_crossover(qdev),
        );
        choice.unwrap_or(PLAIN).matvec & (1 << rows) != 0
    }

    /// Whether `rows` activation rows over this weight take the decode-order mat-vec kernels:
    /// while this thread holds [`DecodeOrder`], at the `reference` level up to
    /// [`MMVQ_PLAIN_BATCH`] rows, and where the timing of the shape chose them.
    pub(super) fn sums_in_order(
        &self,
        qdev: &std::sync::Arc<crate::tensor::cuda::CudaDevice>,
        rows: usize,
    ) -> bool {
        if rows <= 1 {
            return false;
        }
        if DecodeOrder::active() {
            return true;
        }
        if rows > MMVQ_PLAIN_BATCH {
            return false;
        }
        if fixed_order() {
            return true;
        }
        chosen()
            .get(&(qdev.ordinal(), self.dtype, self.n, self.k))
            .is_some_and(|c| c.ordered & (1 << rows) != 0)
    }

    /// Whether the tiled GEMM serves this weight's storage on card `ordinal`.
    pub(super) fn mmq_serves(&self, ordinal: usize) -> bool {
        self.blob.is_some()
            && mmq_supports(self.dtype)
            && self.k.is_multiple_of(mmq_qk(self.dtype))
            && !kat_bad(&KAT_BAD_MMQ, ordinal)
    }

    /// The kernels this weight's shape gives each row count, timed now.
    /// `None` while a graph records on the card.
    /// A timing that fails keeps every row count on the plain mat-vec kernels.
    fn measure_crossover(
        &self,
        qdev: &std::sync::Arc<crate::tensor::cuda::CudaDevice>,
    ) -> Option<Choice> {
        if crate::tensor::cuda_ext::capture_active(&self.device) {
            return None;
        }
        match self.time_crossover(qdev) {
            Ok(choice) => Some(choice),
            Err(e) => {
                tracing::debug!(
                    "mat-vec or tiled GEMM {:?} {}x{} on card {}: untimed, the mat-vec kept: {e}",
                    self.dtype,
                    self.n,
                    self.k,
                    qdev.ordinal()
                );
                Some(PLAIN)
            }
        }
    }

    /// Times the plain and the decode-order mat-vec kernels and the tiled GEMM at every row
    /// count from 2 to [`MMVQ_PLAIN_BATCH`], each with the quantisation of its activation.
    /// Before each call, a write of twice the card's second-level cache evicts the weight, so
    /// each call reads it from memory as a decode step does.
    /// The rounds go on until each pair of kernels at each row count is told apart or tied
    /// within the spread of a call.
    /// At each row count the kernel of the lowest median wins.
    fn time_crossover(
        &self,
        qdev: &std::sync::Arc<crate::tensor::cuda::CudaDevice>,
    ) -> Result<Choice> {
        let started = std::time::Instant::now();
        let blob = self
            .blob
            .as_ref()
            .ok_or_else(|| Error("no weight on the card".into()))?;
        let tag = self.kernel_tag()?;
        let (k, n) = (self.k, self.n);
        let stream = qdev.stream();
        let x = stream
            .alloc_zeros::<f32>(MMVQ_PLAIN_BATCH * k)
            .map_err(|e| Error(format!("activation: {e}")))?;
        if self.mmq_forward(qdev, blob, &x, 0, 2)?.is_none() {
            return Ok(PLAIN);
        }
        let l2 = qdev.mmq_device_info()?.l2_bytes.max(0) as usize;
        let flush = std::cell::RefCell::new(
            stream
                .alloc_zeros::<u8>((2 * l2).max(1))
                .map_err(|e| Error(format!("cache eviction buffer: {e}")))?,
        );
        let counts: Vec<usize> = (2..=MMVQ_PLAIN_BATCH).collect();
        let x = &x;
        let mut runs: Vec<Box<dyn Fn() -> Result<()> + '_>> = Vec::new();
        for &rows in &counts {
            runs.push(Box::new(move || {
                let q81 = crate::tensor::cuda::quantize_q8_1_rows(qdev, x, k, rows)?;
                crate::tensor::cuda::mmvq_f32(qdev, tag, blob, &q81, k, n, rows, false).map(drop)
            }));
        }
        for &rows in &counts {
            runs.push(Box::new(move || {
                let q81 = crate::tensor::cuda::quantize_q8_1_rows(qdev, x, k, rows)?;
                crate::tensor::cuda::mmvq_decode_order::<f32>(
                    qdev, tag, "f32", blob, &q81, k, n, rows, false,
                )
                .map(drop)
            }));
        }
        for &rows in &counts {
            runs.push(Box::new(move || {
                match self.mmq_forward(qdev, blob, x, 0, rows)? {
                    Some(_) => Ok(()),
                    None => Err(Error(format!("no tile at {rows} rows"))),
                }
            }));
        }
        let m = counts.len();
        let (plain, ordered, tiled) = (|i: usize| i, |i: usize| m + i, |i: usize| 2 * m + i);
        let t = timings(
            &runs,
            1,
            || {
                stream
                    .memset_zeros(&mut *flush.borrow_mut())
                    .map_err(|e| Error(format!("cache eviction: {e}")))
            },
            || qdev.synchronize(),
            |t| {
                (0..m).all(|i| {
                    t.settled(plain(i), ordered(i))
                        && t.settled(plain(i), tiled(i))
                        && t.settled(ordered(i), tiled(i))
                })
            },
        )?;
        let mut choice = Choice {
            matvec: 1 << 1,
            ordered: 0,
        };
        for (i, rows) in counts.iter().enumerate() {
            let faster = |a: usize, b: usize| t.median[a] <= t.median[b];
            let in_order = faster(ordered(i), plain(i));
            let matvec = if in_order { ordered(i) } else { plain(i) };
            if faster(matvec, tiled(i)) {
                choice.matvec |= 1 << rows;
                if in_order {
                    choice.ordered |= 1 << rows;
                }
            }
        }
        let round = |v: &[f64]| {
            v.iter()
                .map(|v| (v * 10.0).round() / 10.0)
                .collect::<Vec<_>>()
        };
        let rows_of = |mask: u32| {
            (1..=MMVQ_PLAIN_BATCH)
                .filter(|r| mask & (1 << r) != 0)
                .collect::<Vec<_>>()
        };
        crate::tensor::choice::log_pick(
            "quantised product of 2 to 8 rows",
            &format!("{:?} {n}x{k}", self.dtype),
            &format!("card {}", qdev.ordinal()),
            &format!(
                "mat-vec at rows {:?}, in decode order at {:?}",
                rows_of(choice.matvec),
                rows_of(choice.ordered)
            ),
            &format!(
                "medians from 2 rows: plain {:?} us, decode order {:?} us, tiled {:?} us, {} \
                 rounds in {} ms",
                round(&t.median[..m]),
                round(&t.median[m..2 * m]),
                round(&t.median[2 * m..]),
                t.rounds,
                started.elapsed().as_millis()
            ),
        );
        Ok(choice)
    }
}

/// The kernels of a few-row product as the microbench names them, in sweep order.
#[cfg(feature = "microbench")]
pub const KERNELS: [&str; 3] = ["plain mat-vec", "decode-order mat-vec", "tiled"];

#[cfg(feature = "microbench")]
impl QKernelMatMul {
    /// `rows` rows of `x` through kernel `kernel` of [`KERNELS`], with the quantisation of the
    /// activation.
    pub fn product_through(
        &self,
        x: &crate::tensor::gpu_runtime::driver::CudaSlice<f32>,
        rows: usize,
        kernel: usize,
    ) -> Result<()> {
        let (crate::tensor::Device::Cuda(qdev), Some(blob)) = (&self.device, self.blob.as_ref())
        else {
            return Err(Error("no weight on a card".into()));
        };
        let (tag, k, n) = (self.kernel_tag()?, self.k, self.n);
        match kernel {
            0 | 1 => {
                let q81 = crate::tensor::cuda::quantize_q8_1_rows(qdev, x, k, rows)?;
                match kernel {
                    0 => crate::tensor::cuda::mmvq_f32(qdev, tag, blob, &q81, k, n, rows, false)
                        .map(drop),
                    _ => crate::tensor::cuda::mmvq_decode_order::<f32>(
                        qdev, tag, "f32", blob, &q81, k, n, rows, false,
                    )
                    .map(drop),
                }
            }
            _ => match self.mmq_forward(qdev, blob, x, 0, rows)? {
                Some(_) => Ok(()),
                None => Err(Error(format!("no tile at {rows} rows"))),
            },
        }
    }

    /// The kernel of [`KERNELS`] this weight's shape takes for `rows` rows, timing the shape
    /// first if it was not.
    pub fn picked_kernel(&self, rows: usize) -> Option<usize> {
        let crate::tensor::Device::Cuda(qdev) = &self.device else {
            return None;
        };
        if !self.matvec_serves(qdev, rows) {
            return Some(2);
        }
        Some(usize::from(self.sums_in_order(qdev, rows)))
    }
}
