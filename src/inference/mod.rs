// Native tensor ops, our own replacement for candle_nn.
// Native weight loader (VarBuilder + builders + Conv1d) for
// the image/audio/vision inference models. Safetensors-backed; the training
// path (VarMap/autograd) is deliberately not covered.
// The expert kernels, the quantised kernels and the CPU expert-GEMM fallback, from the
// tensor layer. The CUDA build also carries the fallback, so the single binary serves MoE
// arches on CPU (`serve --cpu` / `--num-gpu 0`): lfm2/nemotron MoE branch to `moe_cpu` at
// their call sites when the activation is on CPU.
#[cfg(feature = "gpu")]
pub use loken_tensor::inference::quantized_cuda;
pub use loken_tensor::inference::{moe_cpu, moe_cuda};

pub mod engine;
pub mod generic_transformer;
pub mod media_facts;
pub mod model_facts;

// Re-export engine submodules directly
pub use engine::llm_engine;

pub use engine::{InferenceEngine, LlmEngine};
// The layer bench and the pieces the microbenches share; a developer's feature.
#[cfg(feature = "microbench")]
pub mod bench;
pub mod cache;
pub mod codec;
pub mod expert_counters;
pub use loken_tensor::inference::kernel;
pub mod load;
pub mod media;
pub mod model;
#[cfg(feature = "opencl")]
// The OpenCL layer stack sits beside the kernels it launches and compiles here, so that its
// test probes serve the tests of the layers above it.
#[path = "kernel/opencl_stack.rs"]
pub mod opencl_stack;
pub mod place;
pub mod prompt_embeds;
pub mod sample;
pub mod serve;
#[cfg(feature = "vulkan")]
// The Vulkan layer stack and its shaders compile here for the same reason.
#[path = "kernel/vulkan/mod.rs"]
pub mod vulkan;
pub use loken_tensor::inference::stage_prof;
pub mod token;
