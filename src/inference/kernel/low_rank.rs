//! The low-rank pairs an accelerator stack adds to the outputs of its projections.
//!
//! A pair corrects one projection of one layer of the stack.
//! The stack adds `strength * (x . down^T) . up^T` to the projection's output, where `x` is the
//! projection's input as f32.

/// The projections of a layer a pair names, in the order of the adapter sites.
pub const Q: usize = 0;
pub const K: usize = 1;
pub const V: usize = 2;
pub const O: usize = 3;
pub const GATE: usize = 4;
pub const UP: usize = 5;
pub const DOWN: usize = 6;

/// One pair on one projection of one layer, as host floats.
#[derive(Debug, Clone)]
pub struct LowRank {
    /// The layer, counted from the first layer of the stack that takes the pair.
    pub layer: usize,
    /// The projection: [`Q`], [`K`], [`V`], [`O`], [`GATE`], [`UP`] or [`DOWN`].
    pub site: usize,
    pub rank: usize,
    /// The inputs of the projection.
    pub cols: usize,
    /// The outputs of the projection.
    pub rows: usize,
    /// `[rank, cols]`, row-major.
    pub down: Vec<f32>,
    /// `[rows, rank]`, row-major.
    pub up: Vec<f32>,
}

impl LowRank {
    /// Bytes the pair takes on a device, as f32.
    pub fn bytes(&self) -> u64 {
        ((self.down.len() + self.up.len()) * 4) as u64
    }

    /// Whether the floats fill the shape the pair states.
    pub fn is_whole(&self) -> bool {
        self.rank > 0
            && self.down.len() == self.rank * self.cols
            && self.up.len() == self.rows * self.rank
    }
}
