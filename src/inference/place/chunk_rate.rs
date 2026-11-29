//! The rows a prefill chunk needs before a card's products stop gaining speed per row.
//!
//! A product of a model's widest layer projection is timed on the card at chunks of 1 tile of
//! rows, then 2, 4 and so on.
//! Each chunk is timed as many times as the card's product probe times its product: the fastest gives its rate in rows per second,
//! and the spread of the times gives the noise of that rate.
//! The plateau is the first chunk whose doubled chunk is not faster per row beyond that noise.
//! The rates are kept, so a plan can price a prompt read at any of the timed chunks.

#[cfg(feature = "gpu")]
use crate::inference::place::device_probe::PRODUCT_REPS;
use crate::tensor::quantized::{gguf_file, GgmlDType};
use std::collections::HashMap;
use std::sync::Mutex;

/// The rows a card reads per second through a product at each timed chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkRates {
    /// `(rows, rows per second)`, the chunks in increasing order.
    pub rates: Vec<(usize, f64)>,
    /// The first chunk whose doubled chunk gains no speed per row beyond the noise.
    pub plateau: usize,
    /// Floating operations of 1 row through the timed product.
    pub flops_per_row: f64,
}

impl ChunkRates {
    /// The rate of the largest timed chunk not above `rows`, the first chunk's below it.
    pub fn rate_at(&self, rows: usize) -> f64 {
        self.rates
            .iter()
            .take_while(|(r, _)| *r <= rows)
            .last()
            .or(self.rates.first())
            .map_or(0.0, |&(_, rate)| rate)
    }
}

/// The shape a product of the model is timed at: its format, its output and input widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProductShape {
    pub dtype: GgmlDType,
    pub out: usize,
    pub inp: usize,
}

/// The widest projection of the first block of the file, routed experts left out.
pub fn widest_projection(content: &gguf_file::Content) -> Option<ProductShape> {
    content
        .tensor_infos
        .iter()
        .filter(|(name, info)| {
            name.starts_with("blk.0.") && !name.contains("_exps") && info.shape.dims().len() == 2
        })
        .map(|(_, info)| {
            let d = info.shape.dims();
            ProductShape {
                dtype: info.ggml_dtype,
                out: d[0],
                inp: d[1],
            }
        })
        .max_by_key(|s| (s.out * s.inp, s.out))
}

/// The rates measured once per card and shape.
static MEASURED: Mutex<Option<HashMap<(usize, ProductShape), ChunkRates>>> = Mutex::new(None);

/// The rates of `shape` on card `card`, chunks of whole tiles up to `most` rows, measured once.
/// The search stops at the first chunk that does not run.
/// `None` without a card, or when the product does not run.
pub fn chunk_rates(card: usize, shape: ProductShape, most: usize) -> Option<ChunkRates> {
    let key = (card, shape);
    if let Some(known) = MEASURED
        .lock()
        .ok()
        .and_then(|m| m.as_ref().and_then(|m| m.get(&key).cloned()))
    {
        return Some(known);
    }
    let rates = measure(card, shape, most)?;
    tracing::info!(
        "prefill product of {:?} {}x{} on card {card}: {}; plateau at {} rows",
        shape.dtype,
        shape.out,
        shape.inp,
        rates
            .rates
            .iter()
            .map(|(r, s)| format!("{r} rows {s:.0}/s"))
            .collect::<Vec<_>>()
            .join(", "),
        rates.plateau
    );
    if let Ok(mut m) = MEASURED.lock() {
        m.get_or_insert_with(HashMap::new)
            .insert(key, rates.clone());
    }
    Some(rates)
}

/// The plateau of `rates`: the first chunk whose next chunk reads fewer rows per second than
/// its own rate grown by its noise.
fn plateau_of(rates: &[(usize, f64, f64)]) -> Option<usize> {
    rates
        .windows(2)
        .find(|w| w[1].1 <= w[0].1 * (1.0 + w[0].2))
        .map(|w| w[0].0)
}

#[cfg(feature = "gpu")]
fn measure(card: usize, shape: ProductShape, most: usize) -> Option<ChunkRates> {
    use crate::tensor::quantized::{QMatMul, QTensor};
    use crate::tensor::{Device, Tensor};
    let dev = Device::new_cuda(card).ok()?;
    let stream = crate::tensor::cuda_ext::stream_of(&dev).ok()?;
    let host = Tensor::randn(0.0f32, 1.0, (shape.out, shape.inp), &Device::Cpu).ok()?;
    // CONVERSION: synthetic weight of the model's shape for a timing, no stored weight.
    let weight = QTensor::quantize_onto(&host, shape.dtype, &dev)
        .or_else(|_| QTensor::quantize_onto(&host, GgmlDType::Q8_0, &dev))
        .ok()?;
    let product = QMatMul::from_qtensor(weight).ok()?;
    let tile = crate::inference::engine::model_backend::prefill_tile_rows();
    let mut timed: Vec<(usize, f64, f64)> = Vec::new();
    let mut rows = tile;
    // A chunk that does not run, out of memory or otherwise, ends the search.
    while rows <= most.max(tile) {
        let Some((fastest, slowest)) = time_rows(&product, &stream, &dev, rows, shape.inp) else {
            break;
        };
        timed.push((rows, rows as f64 / fastest, (slowest - fastest) / fastest));
        if plateau_of(&timed).is_some() {
            break;
        }
        rows *= 2;
    }
    let plateau = plateau_of(&timed).unwrap_or(timed.last()?.0);
    Some(ChunkRates {
        rates: timed.iter().map(|&(r, s, _)| (r, s)).collect(),
        plateau,
        flops_per_row: 2.0 * (shape.out * shape.inp) as f64,
    })
}

/// The fastest and the slowest of [`PRODUCT_REPS`] products of `rows` rows, in seconds, after
/// a first run that loads the kernels and sizes the buffers.
#[cfg(feature = "gpu")]
fn time_rows(
    product: &crate::tensor::quantized::QMatMul,
    stream: &crate::tensor::cuda_ext::CudaStream,
    dev: &crate::tensor::Device,
    rows: usize,
    inp: usize,
) -> Option<(f64, f64)> {
    let x = crate::tensor::Tensor::randn(0.0f32, 1.0, (rows, inp), dev).ok()?;
    product.forward(&x).ok()?;
    stream.synchronize().ok()?;
    let mut fastest = f64::INFINITY;
    let mut slowest = 0f64;
    for _ in 0..PRODUCT_REPS {
        let started = std::time::Instant::now();
        product.forward(&x).ok()?;
        stream.synchronize().ok()?;
        let secs = started.elapsed().as_secs_f64();
        fastest = fastest.min(secs);
        slowest = slowest.max(secs);
    }
    Some((fastest, slowest))
}

#[cfg(not(feature = "gpu"))]
fn measure(_card: usize, _shape: ProductShape, _most: usize) -> Option<ChunkRates> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plateau is the first chunk the next one does not beat beyond its noise.
    #[test]
    fn the_plateau_is_where_doubling_stops_paying() {
        let rates = [
            (128, 1000.0, 0.01),
            (256, 1900.0, 0.01),
            (512, 3000.0, 0.02),
            (1024, 3050.0, 0.02),
            (2048, 3100.0, 0.02),
        ];
        assert_eq!(plateau_of(&rates), Some(512));
        assert_eq!(plateau_of(&rates[..2]), None);
    }

    /// A rate is read at the largest timed chunk not above the rows asked for.
    #[test]
    fn a_rate_is_read_at_the_chunk_below() {
        let r = ChunkRates {
            rates: vec![(128, 10.0), (256, 20.0), (512, 30.0)],
            plateau: 256,
            flops_per_row: 1.0,
        };
        assert_eq!(r.rate_at(300), 20.0);
        assert_eq!(r.rate_at(64), 10.0);
        assert_eq!(r.rate_at(4096), 30.0);
    }
}
