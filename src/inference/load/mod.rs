//! Getting weights off disk: the quantised formats, the adapters, and the
//! managers that resolve a model name to files.
//!
//! Callers name a module through this directory - `crate::inference::load::<module>` - so the path says which
//! part of the system a file belongs to, which is the whole reason the directory exists.
pub mod awq;
pub mod awq_loader;
pub mod block_scaled_convert;
pub mod bnb;
pub mod calibrated;
pub mod calibration;
pub mod compensate;
pub mod fetch;
pub mod fp8_scaled;
pub mod gptq;
pub mod hf_config;
pub mod hub;
pub mod huggingface_manager;
pub mod model_dirs;
pub mod model_manager;
pub mod mtp_head;
pub mod ollama_manager;
pub mod onnx;
#[cfg(feature = "image")]
pub mod onnx_exec;
pub mod requantize;
pub mod shapes;
pub mod variant_files;
// Low-rank adapters: reading them off disk is a loading concern, and applying them is
// the projection's, so the type lives with the layers and the reader lives here.
pub mod lora;

// The loader's encoders held to ggml's on the same rows.
#[cfg(test)]
mod ggml_parity;

// The card kernels of the tensor layer held to this layer's host code.
#[cfg(all(test, feature = "gpu"))]
mod tensor_card_tests;
