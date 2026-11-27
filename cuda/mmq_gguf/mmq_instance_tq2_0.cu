#include "mmq_common.cuh"
#include "mmq_gguf.cuh"
#include "mmq_launch.cuh"

// Experts only: the expert-batched entry point is the one built for this format.
MMQ_MOE_ENTRY_POINT(GGML_TYPE_TQ2_0, tq2_0)
