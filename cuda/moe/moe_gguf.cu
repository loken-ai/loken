/**
 * @brief Expert GEMMs over GGUF-quantised weights, for Mixture-of-Experts decode.
 *
 * A routed pair - one token and one expert - is a block. The block's warps each take a strip of
 * that expert's output rows and walk the k axis, multiplying the expert's quantised weight blocks
 * against the token's activation, which the launcher has quantised to q8_1 first. The kernels
 * here differ only in what they do with a row's total: write it, scale it and accumulate it into
 * a real token's row, or pair it with a second GEMM's total through a gated activation.
 */
#include "gguf.cuh"
#include "gguf_iq.cuh"
#include "mxfp4_moe.cuh"
#include "stream_scratch.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <type_traits>
#include <cassert>
#include <mutex>
#include <vector>

// A row is padded to this many values before it is quantised, so that every format's block size
// divides it and a row is a whole number of blocks whatever k the model has.
constexpr int MATRIX_ROW_PADDING = 512;

namespace {

// The buffers of one use on one stream of one card.
struct stream_scratch_slot {
    int device;
    cudaStream_t stream;
    void* ptr;
    size_t bytes;
    // Every buffer the slot grew through, `ptr` included.
    std::vector<void*> kept;
};

struct stream_scratch_table {
    std::vector<stream_scratch_slot> slots;
    std::mutex lock;
};

stream_scratch_table g_stream_scratch[STREAM_SCRATCH_USES];

}  // namespace

stream_scratch_reservation reserve_stream_scratch(stream_scratch_use use, size_t needed,
                                                  cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);

    stream_scratch_table& table = g_stream_scratch[use];
    std::unique_lock<std::mutex> held(table.lock);
    stream_scratch_slot* slot = nullptr;
    for (stream_scratch_slot& s : table.slots) {
        if (s.device == dev && s.stream == stream) {
            slot = &s;
            break;
        }
    }
    if (!slot) {
        table.slots.push_back({dev, stream, nullptr, 0, {}});
        slot = &table.slots.back();
    }
    if (needed > slot->bytes) {
        // Doubling bounds how many smaller buffers the slot keeps.
        const size_t doubled = needed > 2 * slot->bytes ? needed : 2 * slot->bytes;
#if !defined(GGML_USE_HIP)
        // A stream that is being captured gets a plain allocation.
        // A stream-ordered one would be a node of the graph, and its memory the graph's.
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &capturing);
#endif
        void* grown = nullptr;
        size_t bytes = 0;
        // The doubled size first, then exactly what the call needs.
        for (const size_t want : {doubled, needed}) {
#if defined(GGML_USE_HIP)
            // The HIP build takes every allocation outside stream order.
            const cudaError_t status = cudaMalloc(&grown, want);
#else
            const cudaError_t status = capturing == cudaStreamCaptureStatusNone
                                           ? cudaMallocAsync(&grown, want, stream)
                                           : cudaMalloc(&grown, want);
#endif
            if (status == cudaSuccess) {
                bytes = want;
                break;
            }
            cudaGetLastError();
            grown = nullptr;
        }
        if (grown == nullptr) {
            return {std::move(held), nullptr};
        }
        slot->kept.push_back(grown);
        slot->ptr = grown;
        slot->bytes = bytes;
    }
    return {std::move(held), slot->ptr};
}

extern "C" void loken_stream_scratch_release() {
    int dev = 0;
    cudaGetDevice(&dev);
    for (stream_scratch_table& table : g_stream_scratch) {
        std::lock_guard<std::mutex> held(table.lock);
        for (auto it = table.slots.begin(); it != table.slots.end();) {
            if (it->device != dev) {
                ++it;
                continue;
            }
            for (void* p : it->kept) cudaFree(p);
            it = table.slots.erase(it);
        }
    }
}

using y_q8_1_reservation = stream_scratch_reservation;

// Where a launch stages the activation it quantised to q8_1.
static y_q8_1_reservation get_y_q8_1_scratch(size_t needed, cudaStream_t stream) {
    return reserve_stream_scratch(STREAM_SCRATCH_Y_Q8_1, needed, stream);
}

/// The activation, quantised to q8_1 on `stream`, with its buffer still reserved.
///
/// Every launcher below starts this way, and the reservation travels back with the pointer
/// because the two launches have to reach the stream as a pair: the buffer belongs to the
/// stream, not to the caller, and another thread's quantise landing in between is what the
/// GEMM would then read.
static y_q8_1_reservation stage_activation(const float* inputs, int rows, int size_k,
                                           int k_padded, cudaStream_t stream) {
    const dim3 grid(ceil_div(k_padded, CUDA_QUANTIZE_BLOCK_SIZE), rows, 1);
    const dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const size_t bytes = (size_t)rows * (k_padded / QK8_1) * sizeof(block_q8_1);
    y_q8_1_reservation staged = get_y_q8_1_scratch(bytes, stream);
    if (staged.ptr == nullptr) return staged;
    quantize_q8_1<<<grid, block, 0, stream>>>(inputs, staged, size_k, k_padded);
    return staged;
}

/// The shape one routed GEMM works in.
///
/// These six numbers travelled together through every kernel signature and every launch macro
/// here, always in the same order, and a launcher that swapped two of them would still compile.
/// Named once, they cannot be swapped, and a kernel has one place to read its shape from.
struct moe_dims {
    int experts;       // experts the weight tensor holds
    int topk;          // routed pairs per real token
    int pairs;         // entries of the sorted routing this launch covers
    int cols;          // output rows one expert has
    int depth;         // k, as the weight blocks store it
    int depth_padded;  // k, as the activation was padded to before quantisation
    // A second tensor of experts the slots from `alt_from` on are read from, as slot
    // `expert - alt_from` of it: the cache of a tier lives in two allocations, one a prefill can
    // take back, and one launch serves the slots of both. `alt_a` stands in for the weights (or
    // the gate), `alt_b` for the up weights.
    const void * alt_a;
    const void * alt_b;
    int alt_from;
    // Pairs to run, read on the card at launch time, or null: all of `pairs`. The host writes
    // it after the launch was recorded, so a replayed graph runs what the host handed it.
    const unsigned int * live;
    // Where the card reads the second tensors' addresses at launch time, or null: `alt_a` and
    // `alt_b` as given. Entry 0 stands for `alt_a`, entry 1 for `alt_b`; a null entry holds no
    // expert, and no routed pair names a slot in it. A recorded launch keeps reading the
    // tensors the host last wrote there.
    const void * const * alt_at;
};

/// How a mat-vec launch is spread over the card: a warp per strip of output rows, a row of
/// blocks per routed pair.
struct moe_launch {
    dim3 grid;
    dim3 block;
};

/// The warps every mat-vec block this thread launches takes in place of the launch's own
/// count, 0 for none: the host's timing of the count sets it around each launch.
static thread_local int forced_mat_vec_warps = 0;

/// The warps of a mat-vec block: `own`, or the count the microbench forces.
/// A warp owns whole rows, so the count moves no bits.
static int mat_vec_warps(int own) {
    return forced_mat_vec_warps > 0 ? forced_mat_vec_warps : own;
}

/// Makes every mat-vec block this thread launches take `warps` warps, 0 for the launch's own
/// count.
extern "C" void loken_moe_force_mat_vec_warps(int warps) { forced_mat_vec_warps = warps; }

static moe_launch mat_vec_launch(int cols, int pairs, int warps, int rows_per_warp) {
    moe_launch shape;
    shape.grid  = dim3(ceil_div(cols, warps * rows_per_warp), pairs, 1);
    shape.block = dim3(WARP_SIZE, warps, 1);
    return shape;
}

namespace loken_moe {

/// Where a thread sits and which entry of the routing its block serves.
///
/// A block owns one routed pair and a strip of `warps * ROWS_PER_WARP` output rows; a warp owns
/// `ROWS_PER_WARP` contiguous rows inside that strip.
struct warp_slot {
    int lane;   // thread within the warp
    int warp;   // warp within the block
    int warps;  // warps the block was launched with
    int row0;   // first output row this warp writes
    int pair;   // entry of the sorted routing this block serves
};

template <int ROWS_PER_WARP>
static __device__ __forceinline__ warp_slot claim_slot() {
    warp_slot slot;
    slot.lane  = threadIdx.x;
    slot.warp  = threadIdx.y;
    slot.warps = blockDim.y;
    slot.row0  = blockIdx.x * slot.warps * ROWS_PER_WARP + slot.warp * ROWS_PER_WARP;
    slot.pair  = blockIdx.y;
    return slot;
}

/// One entry of the routing: the pair id the sort produced, and the expert it names.
struct routed_pair {
    int token;
    int expert;
};

static __device__ __forceinline__ routed_pair read_routing(
    const int32_t * __restrict__ sorted_token_ids, const int32_t * __restrict__ expert_ids,
    int pair) {
    routed_pair routed;
    routed.token  = sorted_token_ids[pair];
    routed.expert = expert_ids[pair];
    return routed;
}

/// One expert's slab of weights, out of a tensor holding `rows` rows per expert.
///
/// A row is `depth / qk` blocks and a block is one struct, so an expert is that many structs
/// times its row count - the same arithmetic whether the caller's rows are one projection or
/// two of them concatenated.
template <int qk, typename block_t>
static __device__ __forceinline__ const block_t * expert_slab(
    const void * __restrict__ base, int expert, int rows, int depth) {
    const size_t slab_bytes = (size_t)(rows * depth) / qk * sizeof(block_t);
    return (const block_t *)((const char *)base + (size_t)expert * slab_bytes);
}

/// The second tensor standing for `alt_a` (`which` 0) or `alt_b` (1): read from `dims.alt_at`
/// when the launch was given one.
static __device__ __forceinline__ const void * alt_stack(const moe_dims & dims, int which) {
    if (dims.alt_at != nullptr) return dims.alt_at[which];
    return which == 0 ? dims.alt_a : dims.alt_b;
}

/// [`expert_slab`] over two tensors: the slots from `dims.alt_from` on are in `alt`.
template <int qk, typename block_t>
static __device__ __forceinline__ const block_t * expert_slab_alt(
    const void * __restrict__ base, const void * __restrict__ alt, const moe_dims & dims,
    int expert, int rows, int depth) {
    if (alt != nullptr && expert >= dims.alt_from) {
        return expert_slab<qk, block_t>(alt, expert - dims.alt_from, rows, depth);
    }
    return expert_slab<qk, block_t>(base, expert, rows, depth);
}

/// One row of the quantised activation. Rows are `depth_padded` wide, not `depth`: padding is
/// what makes a row a whole number of q8_1 blocks.
static __device__ __forceinline__ const block_q8_1 * activation_row(
    const void * __restrict__ base, int row, int depth_padded) {
    const size_t row_bytes = (size_t)depth_padded / QK8_1 * sizeof(block_q8_1);
    return (const block_q8_1 *)((const char *)base + (size_t)row * row_bytes);
}

/// The output row a token writes into.
static __device__ __forceinline__ float * output_row(
    float * __restrict__ base, int token, int cols) {
    return base + (size_t)token * (size_t)cols;
}

/// How one lane walks the k axis.
///
/// A weight block takes `qi / vdr` lanes, each responsible for `vdr` ints of codes inside it.
/// Those lanes start at consecutive blocks, so a warp covers `vdr * WARP_SIZE / qi` blocks in
/// one pass and then advances by that much.
struct k_walk {
    int first;    // first weight block this lane reads
    int step;     // blocks a warp covers in one pass
    int codes;    // where this lane's codes start inside a block
    int per_row;  // weight blocks in one row
};

template <int qk, int qi, int vdr>
static __device__ __forceinline__ k_walk plan_k_walk(int lane, int depth) {
    k_walk walk;
    walk.per_row = depth / qk;
    walk.step    = vdr * WARP_SIZE / qi;
    walk.first   = lane / (qi / vdr);
    walk.codes   = vdr * (lane % (qi / vdr));
    return walk;
}

/// The activation block that lines up with weight block `kbx`.
///
/// The weights' block is `qk` values wide and the activation's is QK8_1; where the format's is
/// wider, one weight block spans several activation blocks and the dot product is handed the
/// first of them.
template <int qk>
static __device__ __forceinline__ const block_q8_1 * paired_activation(
    const block_q8_1 * __restrict__ y, int kbx) {
    return &y[kbx * (qk / QK8_1)];
}

/// The warp's output rows against one activation row.
///
/// `w_rows` points at the warp's first row; rows are `walk.per_row` blocks apart. k is walked
/// once for all of them, so the activation block is read at the top of the loop and every row's
/// dot product uses that one read - which is the whole reason a warp takes more than one row.
template <int qk, int qi, typename block_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda,
          int ROWS_PER_WARP>
static __device__ __forceinline__ void accumulate_rows(
    const block_t * __restrict__ w_rows, const block_q8_1 * __restrict__ y,
    const k_walk & walk, int row0, int cols, float (&acc)[ROWS_PER_WARP]) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) acc[r] = 0.0f;

    #pragma unroll
    for (int kbx = walk.first; kbx < walk.per_row; kbx += walk.step) {
        const block_q8_1 * y_blk = paired_activation<qk>(y, kbx);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            if (row0 + r < cols) {
                acc[r] += vec_dot_q_cuda(&w_rows[r * walk.per_row + kbx], y_blk, walk.codes);
            }
        }
    }
}

/// Both halves of a gated FFN against one activation row.
///
/// The gate and the up projection have the same shape and the same input, so one trip along k
/// feeds both: the activation block is read once and used twice. That is what makes the two
/// GEMMs worth fusing into one kernel.
template <int qk, int qi, typename block_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda,
          int ROWS_PER_WARP>
static __device__ __forceinline__ void accumulate_gated_rows(
    const block_t * __restrict__ gate_rows, const block_t * __restrict__ up_rows,
    const block_q8_1 * __restrict__ y, const k_walk & walk, int row0, int cols,
    float (&acc_g)[ROWS_PER_WARP], float (&acc_u)[ROWS_PER_WARP]) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    #pragma unroll
    for (int kbx = walk.first; kbx < walk.per_row; kbx += walk.step) {
        const block_q8_1 * y_blk = paired_activation<qk>(y, kbx);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            if (row0 + r < cols) {
                acc_g[r] += vec_dot_q_cuda(&gate_rows[r * walk.per_row + kbx], y_blk, walk.codes);
                acc_u[r] += vec_dot_q_cuda(&up_rows[r * walk.per_row + kbx],   y_blk, walk.codes);
            }
        }
    }
}

/// Each row's partial sums brought together across the warp and handed to `emit` on lane 0.
///
/// The row test is uniform across the warp - a row depends on the warp, not the lane - so every
/// lane reaches the reduction together, which is what the shuffle needs.
template <int ROWS_PER_WARP, typename Emit>
static __device__ __forceinline__ void emit_rows(
    int lane, int row0, int cols, float (&acc)[ROWS_PER_WARP], Emit emit) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) {
        const int row = row0 + r;
        if (row < cols) {
            const float total = warp_sum(acc[r]);
            if (lane == 0) emit(row, total);
        }
    }
}

/// The same for a gated pair, both halves of a row reduced before either is used.
template <int ROWS_PER_WARP, typename Emit>
static __device__ __forceinline__ void emit_gated_rows(
    int lane, int row0, int cols, float (&acc_g)[ROWS_PER_WARP],
    float (&acc_u)[ROWS_PER_WARP], Emit emit) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) {
        const int row = row0 + r;
        if (row < cols) {
            const float g = warp_sum(acc_g[r]);
            const float u = warp_sum(acc_u[r]);
            if (lane == 0) emit(row, g, u);
        }
    }
}

/*
 * Template Parameters:
 * @tparam qk                Values one weight block holds
 * @tparam qi                Ints of codes one weight block holds
 * @tparam block_t           The weight block struct
 * @tparam vdr               Ints of codes one lane takes from a block
 * @tparam vec_dot_q_cuda    That format's dot product against a q8_1 block
 * @tparam ROWS_PER_WARP     Output rows one warp computes
 */
// One expert GEMM, plain: each routed pair's row of the output is the expert's rows against the
// token's activation, scaled by the routing weight when there is one.
//
// The warp's weight rows are staged in shared memory, so the lanes read them once as a coalesced
// sweep instead of once per pass of the k loop.
template <int qk, int qi, typename block_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ROWS_PER_WARP>
__global__ void loken_moe_gemm_gguf_kernel(
    const void * __restrict__ all_weights,          // [experts, cols, depth], quantised
    const void * __restrict__ all_inputs,           // one q8_1 row per activation row
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ topk_weights,        // one per routed pair, or null
    float * __restrict__ all_outputs,               // one float row per routed pair
    moe_dims dims
) {
    const warp_slot slot = claim_slot<ROWS_PER_WARP>();
    if (slot.row0 >= dims.cols || slot.pair >= dims.pairs) {
        return;
    }
    if (dims.live != nullptr && slot.pair >= (int) *dims.live) return;

    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, slot.pair);
    // A handed pair names one of this launch's rows; one past them adds nothing.
    if (dims.live != nullptr && (routed.token < 0 || routed.token >= dims.pairs)) return;
    if (routed.expert < 0 || routed.expert >= dims.experts) return;

    const float scale = (topk_weights) ? topk_weights[routed.token] : 1.0f;

    const block_t * __restrict__ w_expert =
        expert_slab_alt<qk, block_t>(all_weights, alt_stack(dims, 0), dims, routed.expert, dims.cols, dims.depth);

    // With routing weights, one entry of the routing is one activation row. Without them the
    // entries of a token are consecutive and share the row that token quantised into.
    const int input_row = topk_weights ? routed.token : (routed.token / dims.topk);
    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, input_row, dims.depth_padded);

    const k_walk walk = plan_k_walk<qk, qi, vdr>(slot.lane, dims.depth);

    // The tile holds `warps * ROWS_PER_WARP` rows; each warp fills its own share of it, and
    // every lane copies a stride of each row so the reads coalesce.
    extern __shared__ int8_t shared_bytes[];
    block_t * tile = reinterpret_cast<block_t *>(shared_bytes)
                   + (size_t)slot.warp * ROWS_PER_WARP * walk.per_row;
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) {
        if (slot.row0 + r < dims.cols) {
            const block_t * __restrict__ src = &w_expert[(size_t)(slot.row0 + r) * walk.per_row];
            for (int i = slot.lane; i < walk.per_row; i += WARP_SIZE) {
                tile[r * walk.per_row + i] = src[i];
            }
        }
    }
    __syncthreads();

    float acc[ROWS_PER_WARP];
    accumulate_rows<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP>(
        tile, y_ptr, walk, slot.row0, dims.cols, acc);

    float * __restrict__ out_ptr = output_row(all_outputs, routed.token, dims.cols);
    emit_rows(slot.lane, slot.row0, dims.cols, acc,
              [&](int row, float total) { out_ptr[row] = total * scale; });
}

} // namespace loken_moe

// One arm of a launcher's dispatch: the block type and its dot product are types, not values,
// so a row of `MOE_GGUF_FORMATS` becomes a set of template arguments and this is a macro rather
// than a function. Every format in the table gets an arm, so no weight a caller is allowed to
// send can fall through to `default` and leave the output buffer as it was found.
#define LAUNCH_MOE_GGUF(qk, qi, block_t, vdr, vec_dot_q_cuda) \
    /* The tile: one weight row per warp per row-slot, plus a margin for its alignment. */ \
    const int shared_bytes = dims.depth / qk * sizeof(block_t) * nWraps * ROWS_PER_WARP + 1024; \
    loken_moe::loken_moe_gemm_gguf_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP> \
        <<<shape.grid, shape.block, shared_bytes, stream>>>( \
            weights, y_q8_1, sorted_token_ids, expert_ids, topk_weights, outputs, dims);

extern "C" int loken_moe_gemm_gguf(
    const float* inputs, const void* weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids, const float* topk_weights,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,        // the weight format, numbered as `MOE_GGUF_FORMATS` numbers it
    cudaStream_t stream
) {
    const int kx_padded = pad_to(size_k, MATRIX_ROW_PADDING);
    // With routing weights every entry of the routing has its own activation row; without them
    // `topk` entries share one, so there are that many fewer rows to quantise.
    const int act_rows = topk_weights ? size_m : size_m / topk;
    // Held until the GEMM below is on the stream - see `y_q8_1_reservation`.
    const y_q8_1_reservation y_q8_1 =
        stage_activation(inputs, act_rows, size_k, kx_padded, stream);
    if (y_q8_1.ptr == nullptr) return 1;

    // ROWS_PER_WARP > 1 doubles the per-block shared-memory cost (each warp now caches that
    // many weight rows). On Blackwell the shared-mem-per-block ceiling clamps blocks-resident-
    // per-SM to 1 for ROWS_PER_WARP=2 with K=2048 K-quants, which underutilizes SMs when
    // grid.x is small (e.g. moe_intermediate=768 -> grid.x=96). Keep =1; experiment with larger
    // only when the matmul shape favours it.
    const int nWraps = mat_vec_warps(4);
    constexpr int ROWS_PER_WARP = 1;
    const moe_launch shape = mat_vec_launch(size_n, size_m, nWraps, ROWS_PER_WARP);
    const moe_dims dims = { num_experts, topk, size_m, size_n, size_k, kx_padded, nullptr, nullptr, 0, nullptr, nullptr };

    switch (quant_type) {
#define MOE_CASE(id, name, qk, qi, vdr)                            \
        case id: { LAUNCH_MOE_GGUF(qk, qi, block_##name, vdr, vec_dot_##name##_q8_1); break; }
        MOE_GGUF_FORMATS(MOE_CASE)
#undef MOE_CASE
        default: break;
    }
    // A block shape the card refuses fails the launch, and the caller sees it.
    if (cudaGetLastError() != cudaSuccess) return 3;
    return 0;
}

// ------------------------------------------------------------
// MoE down-projection GEMM with topk reduction fused inline.
//
// Replaces the sequence
//   ys = loken_moe_gemm_gguf(down_inputs, down_w, topk_weights)  // [M*topk, hidden]
//   ys = ys.reshape((M, topk, hidden))?.sum(D::Minus2)?    // [M, hidden]
// with a single CUDA launch that writes scaled partial results directly
// to a pre-zeroed [M, hidden] output via atomicAdd. Saves the explicit
// sum() launch and the [M*topk, hidden] intermediate.
//
// For decode (M=1 real token, topk=8): each (token, expert) pair adds
// its weighted contribution to the same output row. atomicAdd on F32
// has minimal contention at this scale (8 contributors per output
// position scattered across hidden=2048 lanes).
// ------------------------------------------------------------
namespace loken_moe {

template <int qk, int qi, typename block_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void loken_moe_gemm_gguf_down_reduce_kernel(
    const void * __restrict__ all_weights,          // [experts, cols = hidden, depth = inter]
    const void * __restrict__ all_inputs,           // one q8_1 row per routed pair
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ topk_weights,        // one per routed pair, required here
    float * __restrict__ all_outputs,               // one row per routed pair, zeroed; pairs
                                                    // the routing leaves out stay zero
    moe_dims dims,
    const float * __restrict__ down_bias            // [experts, cols] F32, or null
) {
    const warp_slot slot = claim_slot<1>();
    if (slot.row0 >= dims.cols || slot.pair >= dims.pairs) return;
    // A pair past the count the host handed the card adds nothing; the launch zeroed every
    // row before, and a pair the host handed writes the row of its own index, which an idle
    // pair's row must not race.
    if (dims.live != nullptr && slot.pair >= (int) *dims.live) return;

    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, slot.pair);
    // A handed pair names one of this launch's rows; one past them adds nothing.
    if (dims.live != nullptr && (routed.token < 0 || routed.token >= dims.pairs)) return;
    if (routed.expert < 0 || routed.expert >= dims.experts) {
        // A pair the routing leaves out adds nothing. Its row is written zero, so the
        // reduction never reads what an earlier launch left in the scratch.
        if (slot.lane == 0 && routed.token >= 0 && routed.token < dims.pairs) {
            output_row(all_outputs, routed.token, dims.cols)[slot.row0] = 0.0f;
        }
        return;
    }

    const float scale = topk_weights[routed.token];

    const block_t * __restrict__ w_expert =
        expert_slab_alt<qk, block_t>(all_weights, alt_stack(dims, 0), dims, routed.expert, dims.cols, dims.depth);

    // Down's input is per routed pair, so the pair's own index IS its activation row.
    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, routed.token, dims.depth_padded);

    // No shared-memory tile: a warp takes a single row, reads it straight from global, and L1
    // carries whatever reuse the block's other warps give it.
    const k_walk walk = plan_k_walk<qk, qi, vdr>(slot.lane, dims.depth);
    float acc[1];
    accumulate_rows<qk, qi, block_t, vdr, vec_dot_q_cuda, 1>(
        &w_expert[(size_t)slot.row0 * walk.per_row], y_ptr, walk, slot.row0, dims.cols, acc);

    emit_rows(slot.lane, slot.row0, dims.cols, acc, [&](int row, float total) {
        float v = total * scale;
        // Fold the per-expert down bias: out[t] += Σ_slot w[t,s].(down.h + db[e]).
        // The slot's contribution down.h is already xscale; add xscale.db[e][row]
        // so the atomicAdd accumulates the bias term per slot exactly. (Replaces
        // the index_select + broadcast_mul + sum(1) + add chain - which
        // also unblocks CUDA-graph capture: that chain's temporaries relocated.)
        if (down_bias != nullptr) {
            v += scale * down_bias[(size_t)routed.expert * dims.cols + row];
        }
        output_row(all_outputs, routed.token, dims.cols)[row] = v;
    });
}

// Folds each token's `topk` routed rows into its output, in slot order: the same sum on
// every run, where accumulating the pairs as they finish rounds differently each time and,
// through the next layer's top-k, can route a token to other experts.
__global__ void loken_moe_sum_topk_kernel(
    const float * __restrict__ pairs,   // [tokens * topk, cols], one row per routed pair
    float * __restrict__ outputs,       // [tokens, cols], pre-filled with zeros or the residual
    int tokens, int topk, int cols
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)tokens * cols) return;
    const size_t token = i / cols;
    const size_t col = i % cols;
    float acc = outputs[i];
    for (int k = 0; k < topk; ++k) {
        acc += pairs[(token * topk + k) * cols + col];
    }
    outputs[i] = acc;
}

// The same fold with `add` joined after it: `outputs = (the routed rows summed in slot order)
// + add`, written rather than accumulated, so the destination needs no prior fill.
__global__ void loken_moe_sum_topk_add_kernel(
    const float * __restrict__ pairs, const float * __restrict__ add,
    float * __restrict__ outputs, int tokens, int topk, int cols
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)tokens * cols) return;
    const size_t token = i / cols;
    const size_t col = i % cols;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        acc += pairs[(token * topk + k) * cols + col];
    }
    outputs[i] = acc + add[i];
}

} // namespace loken_moe

namespace loken_moe {

// Lanes that share one output row of the narrow down projection, and rows a warp takes.
constexpr int SUB_LANES = 8;
constexpr int SUB_ROWS = WARP_SIZE / SUB_LANES;
// Passes along k a row may take in the narrow kernel: past them a row is wide enough for a
// whole warp.
constexpr int SUB_PASSES_MAX = 8;

// The down projection of `loken_moe_gemm_gguf_down_reduce_kernel` for a row whose k walk is a
// few passes of eight lanes (a 640-deep row in a 32-value format holds forty lane slots): eight
// lanes share a row and a warp takes four, so every lane works on every pass where a whole warp
// would leave most of its second pass idle. The same routed pairs, scale, bias and rows out.
template <int qk, int qi, typename block_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void loken_moe_gemm_gguf_down_reduce_sub8_kernel(
    const void * __restrict__ all_weights,
    const void * __restrict__ all_inputs,
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ topk_weights,
    float * __restrict__ all_outputs,
    moe_dims dims,
    const float * __restrict__ down_bias
) {
    const int lane = threadIdx.x, sub = lane / SUB_LANES, l8 = lane % SUB_LANES;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * SUB_ROWS + sub;
    const int pair = blockIdx.y;
    // The conditions below hold for the whole warp, so no lane leaves a shuffle.
    if (pair >= dims.pairs) return;
    if (dims.live != nullptr && pair >= (int) *dims.live) return;
    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, pair);
    if (dims.live != nullptr && (routed.token < 0 || routed.token >= dims.pairs)) return;
    const bool valid = row < dims.cols;
    if (routed.expert < 0 || routed.expert >= dims.experts) {
        if (valid && l8 == 0 && routed.token >= 0 && routed.token < dims.pairs) {
            output_row(all_outputs, routed.token, dims.cols)[row] = 0.0f;
        }
        return;
    }
    const float scale = topk_weights[routed.token];
    const block_t * __restrict__ w_expert =
        expert_slab_alt<qk, block_t>(all_weights, alt_stack(dims, 0), dims, routed.expert, dims.cols, dims.depth);
    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, routed.token, dims.depth_padded);
    const int per_row = dims.depth / qk;
    constexpr int lanes_per_block = qi / vdr;
    const int slots = per_row * lanes_per_block;
    const block_t * __restrict__ w_row = w_expert + (size_t) (valid ? row : 0) * per_row;
    float acc = 0.0f;
    for (int s = l8; s < slots; s += SUB_LANES) {
        const int kbx = s / lanes_per_block;
        acc += vec_dot_q_cuda(&w_row[kbx], paired_activation<qk>(y_ptr, kbx), vdr * (s % lanes_per_block));
    }
    #pragma unroll
    for (int off = SUB_LANES / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (valid && l8 == 0) {
        float v = acc * scale;
        if (down_bias != nullptr) v += scale * down_bias[(size_t) routed.expert * dims.cols + row];
        output_row(all_outputs, routed.token, dims.cols)[row] = v;
    }
}

} // namespace loken_moe

// A row of `slots` lane slots takes the narrow kernel when eight lanes cover it in a few full
// passes, the warp-per-row kernel otherwise.
#define LAUNCH_MOE_GGUF_DOWN_REDUCE(qk, qi, block_t, vdr, vec_dot_q_cuda) \
    { \
        const int slots = dims.depth / qk * (qi / vdr); \
        if (slots % loken_moe::SUB_LANES == 0 && slots <= loken_moe::SUB_LANES * loken_moe::SUB_PASSES_MAX) { \
            const dim3 grid(ceil_div(size_n, nWraps * loken_moe::SUB_ROWS), size_m, 1); \
            loken_moe::loken_moe_gemm_gguf_down_reduce_sub8_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda> \
                <<<grid, shape.block, 0, stream>>>( \
                    weights, y_q8_1, sorted_token_ids, expert_ids, topk_weights, outputs, \
                    dims, down_bias); \
        } else { \
            loken_moe::loken_moe_gemm_gguf_down_reduce_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda> \
                <<<shape.grid, shape.block, 0, stream>>>( \
                    weights, y_q8_1, sorted_token_ids, expert_ids, topk_weights, outputs, \
                    dims, down_bias); \
        } \
    }

// Initialize an F32 output buffer from an F16 residual. Used to fuse
// the post-MLP residual add into the loken_moe_gemm_gguf_down_reduce kernel:
// instead of alloc_zeros + atomicAdd contributions + later add_residual,
// we init the buffer to residual values then atomicAdd contributions  - 
// the residual add is "free" (one initial cast + write per element).
__global__ void loken_init_f32_from_f16(float* __restrict__ dst, const __half* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void loken_init_f32_from_bf16(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

extern "C" void loken_cast_init_f32_from_dtype(
    float* dst,
    const void* src,
    int n,
    int dtype,                      // 0=f16, 1=bf16
    cudaStream_t stream
) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    if (dtype == 0) {
        loken_init_f32_from_f16<<<grid, block, 0, stream>>>(dst, (const __half*)src, n);
    } else {
#ifndef NO_BF16_KERNEL
        loken_init_f32_from_bf16<<<grid, block, 0, stream>>>(dst, (const __nv_bfloat16*)src, n);
#endif
    }
}

// The ordered fold of `topk` routed rows per token, for launchers in other units.
extern "C" void loken_moe_sum_topk(const float* pairs, float* outputs, int tokens, int topk,
                                   int cols, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = ceil_div(tokens * cols, threads);
    loken_moe::loken_moe_sum_topk_kernel<<<blocks, threads, 0, stream>>>(
        pairs, outputs, tokens, topk, cols);
}

// `add_after`, when given, is joined to each token's folded row and `outputs` is written
// whole; without it `outputs` must be pre-filled and receives the fold added onto it.
static int down_reduce_impl(
    const float* inputs,            // [M*topk, K] f32
    const void*  weights,           // [num_experts, N, K] quantized
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const float* topk_weights,      // [M*topk] f32 - required (not optional)
    float* outputs,                 // [num_real_tokens, N] f32 - pre-filled unless `add_after`
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,                 // the weight format, numbered as `MOE_GGUF_FORMATS` does
    const float* down_bias,         // [num_experts, size_n] F32, or nullptr
    const float* add_after,         // [num_real_tokens, N] F32 joined after the fold, or nullptr
    const void* alt_weights, int alt_from,
    cudaStream_t stream, const unsigned int* live = nullptr, float* pair_rows = nullptr,
    const void* const* alt_at = nullptr
) {
    const int kx_padded = pad_to(size_k, MATRIX_ROW_PADDING);
    // Down quantises one activation row per routed pair - no sharing, so one row per entry -
    // and writes one output row per pair into the same scratch, past the activation, for the
    // ordered sum below. Held until both launches are on the stream - see
    // `y_q8_1_reservation`.
    const size_t act_bytes = pad_to(
        (int)((size_t)size_m * (kx_padded / QK8_1) * sizeof(block_q8_1)), 256);
    const size_t pair_bytes = (size_t)size_m * size_n * sizeof(float);
    // The pairs' rows go to the caller's buffer when it gives one, and the sum is the caller's.
    const y_q8_1_reservation y_q8_1 =
        get_y_q8_1_scratch(act_bytes + (pair_rows != nullptr ? 0 : pair_bytes), stream);
    if (y_q8_1.ptr == nullptr) return 1;
    {
        const dim3 grid(ceil_div(kx_padded, CUDA_QUANTIZE_BLOCK_SIZE), size_m, 1);
        const dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
        quantize_q8_1<<<grid, block, 0, stream>>>(inputs, y_q8_1, size_k, kx_padded);
    }
    // Every routed row is written by the kernel below, a left-out pair as zeros, so the scratch
    // needs no clearing first.
    float* pairs = pair_rows != nullptr ? pair_rows : (float*)((char*)(void*)y_q8_1 + act_bytes);
    float* reduced = outputs;
    outputs = pairs;
    // A launch that runs the pairs the host hands it leaves the others' rows to the sum: zero.
    if (live != nullptr) cudaMemsetAsync(pairs, 0, pair_bytes, stream);

    // Smaller blocks -> more parallelism across SMs (no shared-mem
    // barrier means small blocks are fine). Down has size_n=hidden,
    // typically much larger than gate/up's size_n=moe_inter, so the
    // grid is already big at nWraps=4; leaving =2 for symmetry and
    // marginally better SM occupancy on small batches.
    const int nWraps = mat_vec_warps(2);
    const moe_launch shape = mat_vec_launch(size_n, size_m, nWraps, 1);
    const moe_dims dims = { num_experts, topk, size_m, size_n, size_k, kx_padded, alt_weights, nullptr, alt_from, live, alt_at };

    switch (quant_type) {
#define MOE_CASE(id, name, qk, qi, vdr)                            \
        case id: { LAUNCH_MOE_GGUF_DOWN_REDUCE(qk, qi, block_##name, vdr, vec_dot_##name##_q8_1); break; }
        MOE_GGUF_FORMATS(MOE_CASE)
#undef MOE_CASE
        default: break;
    }
    // A block shape the card refuses fails the launch, and the caller sees it.
    if (cudaGetLastError() != cudaSuccess) return 3;
    if (pair_rows != nullptr) return 0;
    if (add_after) {
        const int threads = 256;
        const int blocks = ceil_div((size_m / topk) * size_n, threads);
        loken_moe::loken_moe_sum_topk_add_kernel<<<blocks, threads, 0, stream>>>(
            pairs, add_after, reduced, size_m / topk, topk, size_n);
    } else {
        loken_moe_sum_topk(pairs, reduced, size_m / topk, topk, size_n, stream);
    }
    return 0;
}

/// `loken_moe_gemm_gguf_down_reduce_two` up to the pairs' rows: `pair_rows` `[size_m, size_n]`
/// takes each routed pair's weighted row, and the caller sums a token's `topk` of them.
extern "C" int loken_moe_gemm_gguf_down_pairs_two(
    const float* inputs, const void* weights, const void* alt_weights, int alt_from,
    const void* const* alt_at,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const float* topk_weights, float* pair_rows,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,
    cudaStream_t stream
) {
    return down_reduce_impl(inputs, weights, sorted_token_ids, expert_ids, topk_weights, nullptr,
        num_experts, topk, size_m, size_n, size_k, quant_type, nullptr, nullptr,
        alt_weights, alt_from, stream, nullptr, pair_rows, alt_at);
}

/// `loken_moe_gemm_gguf_down_pairs_two` over the first `*live` pairs, `live` read on the card;
/// the idle pairs' rows are zero.
extern "C" int loken_moe_gemm_gguf_down_pairs_live(
    const float* inputs, const void* weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const float* topk_weights, float* pair_rows,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type, const unsigned int* live,
    cudaStream_t stream
) {
    return down_reduce_impl(inputs, weights, sorted_token_ids, expert_ids, topk_weights, nullptr,
        num_experts, topk, size_m, size_n, size_k, quant_type, nullptr, nullptr,
        nullptr, 0, stream, live, pair_rows);
}

extern "C" int loken_moe_gemm_gguf_down_reduce(
    const float* inputs, const void* weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const float* topk_weights, float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type, const float* down_bias, const float* add_after,
    cudaStream_t stream
) {
    return down_reduce_impl(inputs, weights, sorted_token_ids, expert_ids, topk_weights, outputs,
        num_experts, topk, size_m, size_n, size_k, quant_type, down_bias, add_after,
        nullptr, 0, stream);
}

/// [`loken_moe_gemm_gguf_down_reduce`] over `num_experts` slots, those from `alt_from` on read
/// from the `alt_weights` tensor (slot `expert - alt_from` of it).
extern "C" int loken_moe_gemm_gguf_down_reduce_two(
    const float* inputs, const void* weights, const void* alt_weights, int alt_from,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const float* topk_weights, float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type, const float* down_bias, const float* add_after,
    cudaStream_t stream
) {
    return down_reduce_impl(inputs, weights, sorted_token_ids, expert_ids, topk_weights, outputs,
        num_experts, topk, size_m, size_n, size_k, quant_type, down_bias, add_after,
        alt_weights, alt_from, stream);
}

// ------------------------------------------------------------
// Fused gate+up MoE GEMM with SiLU activation and elementwise multiply.
//
// Computes:    output[m, n] = silu(dot(gate_w[expert][n], input[m])) *
//                                    dot(up_w[expert][n],   input[m])
//
// Compared to running loken_moe_gemm_gguf twice (once for gate, once for up) and
// then a separate silu+mul elementwise kernel, this fused kernel:
//   • shares the quantize_q8_1 of the input (one launch instead of two  - 
//     the input was already shared, but the host-side kernel invocations
//     each did a separate quantize alloc),
//   • shares the *load* of `y_ptr` block bytes from L1/L2 across the gate
//     and up partial-sum loops (one trip through global memory for the
//     input vector, used twice),
//   • writes a single [M, N] output instead of two [M, N] intermediates +
//     one [M, N] final, halving global-memory write bandwidth and
//     eliminating the activation-and-multiply launches.
// ------------------------------------------------------------
namespace loken_moe {

// No shared-memory tile here. Reading the weights straight from global hits L1/L2 - for typical
// hidden sizes the working set fits - and the shared memory that saves lets more blocks reside
// per SM.
template <int qk, int qi, typename block_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ROWS_PER_WARP>
__global__ void loken_moe_gemm_gguf_gate_up_silu_mul_kernel(
    const void * __restrict__ gate_weights,         // [experts, cols, depth], quantised
    const void * __restrict__ up_weights,           // [experts, cols, depth], quantised
    const void * __restrict__ all_inputs,           // one q8_1 row per token
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    float * __restrict__ all_outputs,               // silu(gate) * up, one row per routed pair
    moe_dims dims
) {
    const warp_slot slot = claim_slot<ROWS_PER_WARP>();
    if (slot.row0 >= dims.cols || slot.pair >= dims.pairs) {
        return;
    }
    if (dims.live != nullptr && slot.pair >= (int) *dims.live) return;

    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, slot.pair);
    // A handed pair names one of this launch's rows; one past them adds nothing.
    if (dims.live != nullptr && (routed.token < 0 || routed.token >= dims.pairs)) return;
    if (routed.expert < 0 || routed.expert >= dims.experts) return;

    const block_t * __restrict__ wg_expert =
        expert_slab_alt<qk, block_t>(gate_weights, alt_stack(dims, 0), dims, routed.expert, dims.cols, dims.depth);
    const block_t * __restrict__ wu_expert =
        expert_slab_alt<qk, block_t>(up_weights, alt_stack(dims, 1), dims, routed.expert, dims.cols, dims.depth);

    // Gate and up never carry the routing weight - only down does - so the `topk` entries of a
    // token share the row that token quantised into.
    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, routed.token / dims.topk, dims.depth_padded);

    const k_walk walk = plan_k_walk<qk, qi, vdr>(slot.lane, dims.depth);
    float acc_g[ROWS_PER_WARP];
    float acc_u[ROWS_PER_WARP];
    accumulate_gated_rows<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP>(
        &wg_expert[(size_t)slot.row0 * walk.per_row],
        &wu_expert[(size_t)slot.row0 * walk.per_row],
        y_ptr, walk, slot.row0, dims.cols, acc_g, acc_u);

    float * __restrict__ out_ptr = output_row(all_outputs, routed.token, dims.cols);
    emit_gated_rows(slot.lane, slot.row0, dims.cols, acc_g, acc_u,
                    [&](int row, float g, float u) {
                        const float silu_g = g / (1.0f + __expf(-g));
                        out_ptr[row] = silu_g * u;
                    });
}

// As gate_up_silu_mul but with the gpt-oss OAI clamped-SwiGLU epilogue and
// optional per-expert gate/up biases - fuses two expert GEMMs + bias-add +
// swiglu into one kernel, never materializing the [M,N] gate/up intermediates.
//   x   = min(gate + gbias, limit)
//   gc  = clamp(up + ubias, -limit, limit)
//   out = (x * sigmoid(alpha * x)) * (1 + gc)
template <int qk, int qi, typename block_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ROWS_PER_WARP>
__global__ void loken_moe_gemm_gguf_gate_up_swiglu_oai_kernel(
    const void * __restrict__ gate_weights,
    const void * __restrict__ up_weights,
    const void * __restrict__ all_inputs,
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ gate_bias,           // [experts, cols] or null
    const float * __restrict__ up_bias,             // [experts, cols] or null
    float * __restrict__ all_outputs,
    moe_dims dims,
    float alpha, float limit
) {
    const warp_slot slot = claim_slot<ROWS_PER_WARP>();
    if (slot.row0 >= dims.cols || slot.pair >= dims.pairs) return;

    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, slot.pair);
    if (routed.expert < 0 || routed.expert >= dims.experts) return;

    const block_t * __restrict__ wg_expert =
        expert_slab_alt<qk, block_t>(gate_weights, alt_stack(dims, 0), dims, routed.expert, dims.cols, dims.depth);
    const block_t * __restrict__ wu_expert =
        expert_slab_alt<qk, block_t>(up_weights, alt_stack(dims, 1), dims, routed.expert, dims.cols, dims.depth);

    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, routed.token / dims.topk, dims.depth_padded);

    const k_walk walk = plan_k_walk<qk, qi, vdr>(slot.lane, dims.depth);
    float acc_g[ROWS_PER_WARP];
    float acc_u[ROWS_PER_WARP];
    accumulate_gated_rows<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP>(
        &wg_expert[(size_t)slot.row0 * walk.per_row],
        &wu_expert[(size_t)slot.row0 * walk.per_row],
        y_ptr, walk, slot.row0, dims.cols, acc_g, acc_u);

    float * __restrict__ out_ptr = output_row(all_outputs, routed.token, dims.cols);
    emit_gated_rows(slot.lane, slot.row0, dims.cols, acc_g, acc_u,
                    [&](int row, float g, float u) {
                        if (gate_bias) g += gate_bias[(size_t)routed.expert * dims.cols + row];
                        if (up_bias)   u += up_bias[(size_t)routed.expert * dims.cols + row];
                        const float x   = fminf(g, limit);
                        const float gc  = fminf(fmaxf(u, -limit), limit);
                        const float sig = 1.0f / (1.0f + __expf(-alpha * x));
                        out_ptr[row] = (x * sig) * (1.0f + gc);
                    });
}

} // namespace loken_moe

#define LAUNCH_MOE_GGUF_GATE_UP(qk, qi, block_t, vdr, vec_dot_q_cuda) \
    loken_moe::loken_moe_gemm_gguf_gate_up_silu_mul_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP> \
        <<<shape.grid, shape.block, 0, stream>>>( \
            gate_weights, up_weights, y_q8_1, sorted_token_ids, expert_ids, outputs, dims);

static int gate_up_silu_mul_impl(
    const float* inputs,
    const void* gate_weights, const void* up_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,        // the weight format, numbered as `MOE_GGUF_FORMATS` numbers it
    const void* alt_gate, const void* alt_up, int alt_from,
    cudaStream_t stream, const unsigned int* live = nullptr, const void* const* alt_at = nullptr
) {
    const int kx_padded = pad_to(size_k, MATRIX_ROW_PADDING);
    // The `topk` entries of a token share one activation row, so there are that many fewer.
    // Held until the GEMM below is on the stream - see `y_q8_1_reservation`.
    const y_q8_1_reservation y_q8_1 =
        stage_activation(inputs, size_m / topk, size_k, kx_padded, stream);
    if (y_q8_1.ptr == nullptr) return 1;

    // Without shared-mem barriers we can use smaller blocks to spread
    // work across more SMs. For typical MoE intermediate sizes (768) at
    // nWraps=4 we'd only generate 192 blocks (1.5/SM on a 128-SM card).
    // nWraps=2 doubles block count to 384, ~3 blocks/SM - better.
    const int nWraps = mat_vec_warps(2);
    constexpr int ROWS_PER_WARP = 1;
    const moe_launch shape = mat_vec_launch(size_n, size_m, nWraps, ROWS_PER_WARP);
    const moe_dims dims = { num_experts, topk, size_m, size_n, size_k, kx_padded, alt_gate, alt_up, alt_from, live, alt_at };

    switch (quant_type) {
#define MOE_CASE(id, name, qk, qi, vdr)                            \
        case id: { LAUNCH_MOE_GGUF_GATE_UP(qk, qi, block_##name, vdr, vec_dot_##name##_q8_1); break; }
        MOE_GGUF_FORMATS(MOE_CASE)
#undef MOE_CASE
        default: break;
    }
    // A block shape the card refuses fails the launch, and the caller sees it.
    if (cudaGetLastError() != cudaSuccess) return 3;
    return 0;
}

extern "C" int loken_moe_gemm_gguf_gate_up_silu_mul(
    const float* inputs,
    const void* gate_weights, const void* up_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,
    cudaStream_t stream
) {
    return gate_up_silu_mul_impl(inputs, gate_weights, up_weights, sorted_token_ids, expert_ids, outputs,
        num_experts, topk, size_m, size_n, size_k, quant_type, nullptr, nullptr, 0, stream);
}

/// [`loken_moe_gemm_gguf_gate_up_silu_mul`] over `num_experts` slots, those from `alt_from` on
/// read from the `alt_gate` and `alt_up` tensors (slot `expert - alt_from` of them).
/// `loken_moe_gemm_gguf_gate_up_silu_mul` over the first `*live` pairs, `live` read on the card.
extern "C" int loken_moe_gemm_gguf_gate_up_silu_mul_live(
    const float* inputs,
    const void* gate_weights, const void* up_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type, const unsigned int* live,
    cudaStream_t stream
) {
    return gate_up_silu_mul_impl(inputs, gate_weights, up_weights, sorted_token_ids, expert_ids, outputs,
        num_experts, topk, size_m, size_n, size_k, quant_type, nullptr, nullptr, 0, stream, live);
}

extern "C" int loken_moe_gemm_gguf_gate_up_silu_mul_two(
    const float* inputs,
    const void* gate_weights, const void* up_weights,
    const void* alt_gate, const void* alt_up, int alt_from, const void* const* alt_at,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,
    cudaStream_t stream
) {
    return gate_up_silu_mul_impl(inputs, gate_weights, up_weights, sorted_token_ids, expert_ids, outputs,
        num_experts, topk, size_m, size_n, size_k, quant_type, alt_gate, alt_up, alt_from, stream,
        nullptr, alt_at);
}

#define LAUNCH_MOE_GGUF_GATE_UP_SWIGLU(qk, qi, block_t, vdr, vec_dot_q_cuda) \
    loken_moe::loken_moe_gemm_gguf_gate_up_swiglu_oai_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP> \
        <<<shape.grid, shape.block, 0, stream>>>( \
            gate_weights, up_weights, y_q8_1, sorted_token_ids, expert_ids, \
            gate_bias, up_bias, outputs, dims, alpha, limit);

// Fused gate+up GEMM with the gpt-oss OAI clamped-SwiGLU epilogue + optional
// per-expert biases.
extern "C" int loken_moe_gemm_gguf_gate_up_swiglu_oai(
    const float* inputs,
    const void* gate_weights, const void* up_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const float* gate_bias, const float* up_bias,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,        // the weight format, numbered as `MOE_GGUF_FORMATS` numbers it
    float alpha, float limit,
    cudaStream_t stream
) {
    const int kx_padded = pad_to(size_k, MATRIX_ROW_PADDING);
    // Held until the GEMM below is on the stream - see `y_q8_1_reservation`.
    const y_q8_1_reservation y_q8_1 =
        stage_activation(inputs, size_m / topk, size_k, kx_padded, stream);
    if (y_q8_1.ptr == nullptr) return 1;

    const int nWraps = mat_vec_warps(2);
    constexpr int ROWS_PER_WARP = 1;
    const moe_launch shape = mat_vec_launch(size_n, size_m, nWraps, ROWS_PER_WARP);
    const moe_dims dims = { num_experts, topk, size_m, size_n, size_k, kx_padded, nullptr, nullptr, 0, nullptr, nullptr };

    switch (quant_type) {
#define MOE_CASE(id, name, qk, qi, vdr)                            \
        case id: { LAUNCH_MOE_GGUF_GATE_UP_SWIGLU(qk, qi, block_##name, vdr, vec_dot_##name##_q8_1); break; }
        MOE_GGUF_FORMATS(MOE_CASE)
#undef MOE_CASE
        default: break;
    }
    // A block shape the card refuses fails the launch, and the caller sees it.
    if (cudaGetLastError() != cudaSuccess) return 3;
    return 0;
}

// ------------------------------------------------------------
// Fused gate+up MoE GEMM with the bounded SwiGLU epilogue.
//
// Computes:    g = min(dot(gate_w[expert][n], input[m]), limit)
//              u = clamp(dot(up_w[expert][n], input[m]), -limit, limit)
//              output[m, n] = silu(g) * u
//
// The clamps are the ones of offload::experts::swiglu, taken in its order.
// ------------------------------------------------------------
namespace loken_moe {

template <int qk, int qi, typename block_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ROWS_PER_WARP>
__global__ void loken_moe_gemm_gguf_gate_up_swiglu_limited_kernel(
    const void * __restrict__ gate_weights,         // [experts, cols, depth], quantised
    const void * __restrict__ up_weights,           // [experts, cols, depth], quantised
    const void * __restrict__ all_inputs,           // one q8_1 row per token
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    float * __restrict__ all_outputs,               // the bounded SwiGLU, one row per routed pair
    moe_dims dims,
    float limit
) {
    const warp_slot slot = claim_slot<ROWS_PER_WARP>();
    if (slot.row0 >= dims.cols || slot.pair >= dims.pairs) return;

    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, slot.pair);
    if (routed.expert < 0 || routed.expert >= dims.experts) return;

    const block_t * __restrict__ wg_expert =
        expert_slab_alt<qk, block_t>(gate_weights, alt_stack(dims, 0), dims, routed.expert, dims.cols, dims.depth);
    const block_t * __restrict__ wu_expert =
        expert_slab_alt<qk, block_t>(up_weights, alt_stack(dims, 1), dims, routed.expert, dims.cols, dims.depth);

    // The `topk` entries of a token share the row that token quantised into.
    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, routed.token / dims.topk, dims.depth_padded);

    const k_walk walk = plan_k_walk<qk, qi, vdr>(slot.lane, dims.depth);
    float acc_g[ROWS_PER_WARP];
    float acc_u[ROWS_PER_WARP];
    accumulate_gated_rows<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP>(
        &wg_expert[(size_t)slot.row0 * walk.per_row],
        &wu_expert[(size_t)slot.row0 * walk.per_row],
        y_ptr, walk, slot.row0, dims.cols, acc_g, acc_u);

    float * __restrict__ out_ptr = output_row(all_outputs, routed.token, dims.cols);
    emit_gated_rows(slot.lane, slot.row0, dims.cols, acc_g, acc_u,
                    [&](int row, float g, float u) {
                        g = fminf(g, limit);
                        u = u < -limit ? -limit : (u > limit ? limit : u);
                        out_ptr[row] = g / (1.0f + __expf(-g)) * u;
                    });
}

} // namespace loken_moe

#define LAUNCH_MOE_GGUF_GATE_UP_LIMITED(qk, qi, block_t, vdr, vec_dot_q_cuda) \
    loken_moe::loken_moe_gemm_gguf_gate_up_swiglu_limited_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP> \
        <<<shape.grid, shape.block, 0, stream>>>( \
            gate_weights, up_weights, y_q8_1, sorted_token_ids, expert_ids, outputs, dims, limit);

// Fused gate+up GEMM with the bounded SwiGLU epilogue, gate and up stacks kept apart.
extern "C" int loken_moe_gemm_gguf_gate_up_swiglu_limited(
    const float* inputs,
    const void* gate_weights, const void* up_weights,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    float* outputs,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int quant_type,        // the weight format, numbered as `MOE_GGUF_FORMATS` numbers it
    float limit,
    cudaStream_t stream
) {
    const int kx_padded = pad_to(size_k, MATRIX_ROW_PADDING);
    // Held until the GEMM below is on the stream - see `y_q8_1_reservation`.
    const y_q8_1_reservation y_q8_1 =
        stage_activation(inputs, size_m / topk, size_k, kx_padded, stream);
    if (y_q8_1.ptr == nullptr) return 1;

    const int nWraps = mat_vec_warps(2);
    constexpr int ROWS_PER_WARP = 1;
    const moe_launch shape = mat_vec_launch(size_n, size_m, nWraps, ROWS_PER_WARP);
    const moe_dims dims = { num_experts, topk, size_m, size_n, size_k, kx_padded, nullptr, nullptr, 0, nullptr, nullptr };

    switch (quant_type) {
#define MOE_CASE(id, name, qk, qi, vdr)                            \
        case id: { LAUNCH_MOE_GGUF_GATE_UP_LIMITED(qk, qi, block_##name, vdr, vec_dot_##name##_q8_1); break; }
        MOE_GGUF_FORMATS(MOE_CASE)
#undef MOE_CASE
        default: break;
    }
    // A block shape the card refuses fails the launch, and the caller sees it.
    if (cudaGetLastError() != cudaSuccess) return 3;
    return 0;
}

// ------------------------------------------------------------
// MoE gate||up GEMM with GELU(tanh) activation and elementwise multiply,
// for the gemma4-MoE concat weight layout where gate and up share one
// [num_experts, 2*N, K] tensor (gate = rows 0..N, up = rows N..2N).
//
// Replaces the gemma4 MoE FFN sequence:
//   gu = loken_moe_gemm_gguf(input, gate_up_exps)         // [M*topk, 2N]
//   gate_act = gelu_tanh(gu[:, :N]); down_in = gate_act * gu[:, N:]
// with a single fused matmul that emits the activated [M*topk, N] output
// directly, saving the [2N] intermediate write + the activation+mul
// elementwise launches.
// ------------------------------------------------------------
namespace loken_moe {

template <int qk, int qi, typename block_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ROWS_PER_WARP>
__global__ void loken_moe_gemm_gguf_gate_up_gelu_mul_concat_kernel(
    const void * __restrict__ gate_up_weights,      // [experts, 2*cols, depth], gate then up
    const void * __restrict__ all_inputs,           // one q8_1 row per token
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ expert_ids,
    float * __restrict__ all_outputs,               // gelu(gate) * up, one row per routed pair
    moe_dims dims
) {
    const warp_slot slot = claim_slot<ROWS_PER_WARP>();
    if (slot.row0 >= dims.cols || slot.pair >= dims.pairs) {
        return;
    }
    if (dims.live != nullptr && slot.pair >= (int) *dims.live) return;

    const routed_pair routed = read_routing(sorted_token_ids, expert_ids, slot.pair);
    // A handed pair names one of this launch's rows; one past them adds nothing.
    if (dims.live != nullptr && (routed.token < 0 || routed.token >= dims.pairs)) return;
    if (routed.expert < 0 || routed.expert >= dims.experts) return;

    // An expert's slab is twice as tall in this layout: the gate's rows, then the up's.
    const block_t * __restrict__ w_expert =
        expert_slab<qk, block_t>(gate_up_weights, routed.expert, dims.cols << 1, dims.depth);

    const k_walk walk = plan_k_walk<qk, qi, vdr>(slot.lane, dims.depth);
    // The up half starts `cols` rows in.
    const block_t * __restrict__ wu_expert = w_expert + (size_t)dims.cols * walk.per_row;

    const block_q8_1 * __restrict__ y_ptr =
        activation_row(all_inputs, routed.token / dims.topk, dims.depth_padded);

    float acc_g[ROWS_PER_WARP];
    float acc_u[ROWS_PER_WARP];
    accumulate_gated_rows<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP>(
        &w_expert[(size_t)slot.row0 * walk.per_row],
        &wu_expert[(size_t)slot.row0 * walk.per_row],
        y_ptr, walk, slot.row0, dims.cols, acc_g, acc_u);

    float * __restrict__ out_ptr = output_row(all_outputs, routed.token, dims.cols);
    emit_gated_rows(slot.lane, slot.row0, dims.cols, acc_g, acc_u,
                    [&](int row, float g, float u) {
                        // GELU, tanh approximation:
                        //   0.5*g*(1 + tanh(sqrt(2/pi)*(g + 0.044715*g^3)))
                        const float g2 = g * g;
                        const float g3 = g2 * g;
                        const float k0 = 0.7978845608028654f;
                        const float k1 = 0.044715f;
                        const float gelu_g = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g3)));
                        out_ptr[row] = gelu_g * u;
                    });
}

} // namespace loken_moe

#define LAUNCH_MOE_GGUF_GATE_UP_GELU_CONCAT(qk, qi, block_t, vdr, vec_dot_q_cuda) \
    loken_moe::loken_moe_gemm_gguf_gate_up_gelu_mul_concat_kernel<qk, qi, block_t, vdr, vec_dot_q_cuda, ROWS_PER_WARP> \
        <<<shape.grid, shape.block, 0, stream>>>( \
            gate_up_weights, y_q8_1, sorted_token_ids, expert_ids, outputs, dims);

extern "C" int loken_moe_gemm_gguf_gate_up_gelu_mul_concat(
    const float* inputs,
    const void* gate_up_weights,                 // [num_experts, 2*size_n, size_k]
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    float* outputs,                              // [size_m, size_n] = gelu(gate) * up
    int num_experts, int topk,
    int size_m,                                  // M*topk (sorted pairs count)
    int size_n,                                  // expert ffn dim (= half of the stored 2N)
    int size_k,
    int quant_type,        // the weight format, numbered as `MOE_GGUF_FORMATS` numbers it
    cudaStream_t stream
) {
    const int kx_padded = pad_to(size_k, MATRIX_ROW_PADDING);
    // Held until the GEMM below is on the stream - see `y_q8_1_reservation`.
    const y_q8_1_reservation y_q8_1 =
        stage_activation(inputs, size_m / topk, size_k, kx_padded, stream);
    if (y_q8_1.ptr == nullptr) return 1;

    const int nWraps = mat_vec_warps(2);
    constexpr int ROWS_PER_WARP = 1;
    const moe_launch shape = mat_vec_launch(size_n, size_m, nWraps, ROWS_PER_WARP);
    const moe_dims dims = { num_experts, topk, size_m, size_n, size_k, kx_padded, nullptr, nullptr, 0, nullptr, nullptr };

    switch (quant_type) {
#define MOE_CASE(id, name, qk, qi, vdr)                            \
        case id: { LAUNCH_MOE_GGUF_GATE_UP_GELU_CONCAT(qk, qi, block_##name, vdr, vec_dot_##name##_q8_1); break; }
        MOE_GGUF_FORMATS(MOE_CASE)
#undef MOE_CASE
        default: break;
    }
    // A block shape the card refuses fails the launch, and the caller sees it.
    if (cudaGetLastError() != cudaSuccess) return 3;
    return 0;
}

// ------------------------------------------------------------
// The rows of a quantised embedding table gathered on the card.
// ------------------------------------------------------------
namespace loken_moe {

/// Row `ids[r]` of an iq4_xs table of `dim` values a row, decoded to `out[r]`: one block a row,
/// a thread a run of thirty-two values. An id at or past `vocab` writes zeros for its row.
__global__ void loken_embed_rows_iq4_xs_kernel(
    const void * __restrict__ table, const uint32_t * __restrict__ ids, int n, int dim, int vocab,
    float * __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int blocks = dim / QK_K;
    const uint32_t id = ids[r];
    const bool ok = id < (uint32_t) vocab;
    const block_iq4_xs * row = (const block_iq4_xs *) table + (size_t) (ok ? id : 0) * blocks;
    for (int run = threadIdx.x; run < blocks * (QK_K / 32); run += blockDim.x) {
        float y[32];
        if (ok) {
            iq4_xs_run(&row[run / (QK_K / 32)], run % (QK_K / 32), y);
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) y[j] = 0.0f;
        }
        float * o = out + (size_t) r * dim + (size_t) run * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) o[j] = y[j];
    }
}

} // namespace loken_moe

extern "C" void loken_embed_rows_iq4_xs(
    const void * table, const uint32_t * ids, int n, int dim, int vocab, float * out, cudaStream_t stream) {
    if (n <= 0) return;
    loken_moe::loken_embed_rows_iq4_xs_kernel<<<n, 128, 0, stream>>>(table, ids, n, dim, vocab, out);
}
