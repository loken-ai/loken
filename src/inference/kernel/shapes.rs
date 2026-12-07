//! The shapes the kernels serve and the rows they size their buffers by.

/// Channels one quantised KV block spans; a head is a whole number of blocks.
pub const KV_BLOCK: usize = crate::tensor::quantized::GgmlDType::Q8_0.block_size();

/// Largest head size the quantised attention kernels are instantiated for: one warp lane per
/// block of channels.
pub const SHAPE_MAX_HEAD_DIM: usize = 512;
/// Largest number of query heads per KV head: each thread keeps one accumulator per query head
/// it serves, so this bounds the registers a shape kernel holds.
pub const SHAPE_MAX_Q_PER_KV: usize = 16;

/// Whether the quantised KV attention kernels can serve this head shape.
pub fn kv_shape_supported(head_dim: usize, n_q_per_kv: usize) -> bool {
    head_dim > 0
        && head_dim.is_multiple_of(KV_BLOCK)
        && head_dim <= SHAPE_MAX_HEAD_DIM
        && (1..=SHAPE_MAX_Q_PER_KV).contains(&n_q_per_kv)
}

/// Whether a token's quantised V bytes can be scattered by the device-position kernel,
/// which moves 4 bytes per thread.
pub fn v_scatter_words_ok(token_bytes: usize) -> bool {
    token_bytes > 0 && token_bytes.is_multiple_of(4)
}

/// Longest draft a drafter is asked for.
pub const DRAFT_MAX: usize = 8;
/// Rows of a verify forward: the token carried forward, then the draft.
pub const VERIFY_ROWS: usize = DRAFT_MAX + 1;

/// Rows a chunk takes on the paths that do not size their chunks from the cards' memory: the
/// batched lanes, the sequence worker, the spliced and codec prompts, and the reserves of the
/// placements outside the LLM load.
/// The LLM prefill sizes its chunk from the measured free memory and bytes per row (see
/// `model_backend::adaptive_prefill_chunk`).
pub const PREFILL_CHUNK_TOKENS: usize = 512;

/// Whether the card recurrence kernels serve these head dimensions.
/// The state is `[v_dim, k_dim]` per head and the kernels hold it square.
/// They instantiate 64, 128 and 256.
pub fn delta_net_head_dim_served(k_dim: usize, v_dim: usize) -> bool {
    k_dim == v_dim && matches!(v_dim, 64 | 128 | 256)
}
