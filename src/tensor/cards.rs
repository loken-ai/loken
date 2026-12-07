//! The cards this process can open, and the timed product every device is ranked on.

/// Side of the square matrices a timed product multiplies, on every runtime.
#[cfg(any(feature = "gpu", feature = "vulkan"))]
pub const PRODUCT_SIDE: usize = 1536;
/// Products a timing runs after its warm-up, on every runtime.
#[cfg(any(feature = "gpu", feature = "vulkan"))]
pub const PRODUCT_REPS: u32 = 4;

/// Free bytes a device needs for a timed product: 3 square matrices of 4-byte values, with the
/// same again for the workspace, and room for the runtime beside them.
#[cfg(any(feature = "gpu", feature = "vulkan"))]
pub fn product_room_bytes() -> u64 {
    6 * (PRODUCT_SIDE * PRODUCT_SIDE * 4) as u64 + (256 << 20)
}

/// GFLOP/s of [`PRODUCT_REPS`] square products of side [`PRODUCT_SIDE`] that took `seconds`:
/// the scale every device is ranked on.
#[cfg(any(feature = "gpu", feature = "vulkan"))]
pub fn product_gflops(seconds: f64) -> Option<u64> {
    let flops = 2.0 * (PRODUCT_SIDE as f64).powi(3) * PRODUCT_REPS as f64;
    (seconds > 0.0).then(|| (flops / seconds / 1e9) as u64)
}

/// The cards this process can use, as `(CUDA ordinal, NVML index)` in ordinal order.
///
/// The driver numbers the cards after `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER`, NVML
/// numbers every card of the machine; the two meet on the PCI bus id. Without CUDA, or when a
/// card's bus id does not resolve, the NVML index stands for the ordinal.
pub fn visible_cards(nvml: &nvml_wrapper::Nvml) -> Vec<(usize, u32)> {
    let all = nvml.device_count().unwrap_or(0);
    // A driver without the toolkit libraries lists cards through NVML that CUDA cannot open:
    // the machine has no usable card.
    #[cfg(feature = "gpu")]
    if !crate::tensor::cuda::runtime::usable() {
        return Vec::new();
    }
    #[cfg(feature = "gpu")]
    {
        use crate::tensor::gpu_runtime::driver::sys::{cuDeviceGetPCIBusId, cudaError_enum};
        let _ = crate::tensor::gpu_runtime::driver::result::init();
        if let Ok(n) = crate::tensor::gpu_runtime::driver::result::device::get_count() {
            let mut out = Vec::new();
            // NVML lists NVIDIA cards only; the runtime numbers them first.
            for ordinal in
                (0..n).filter(|&o| crate::tensor::gpu_runtime::is_nvidia_ordinal(o as usize))
            {
                let mut id = [0 as std::os::raw::c_char; 64];
                let ok = unsafe { cuDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as i32, ordinal) }
                    == cudaError_enum::CUDA_SUCCESS;
                let bus = ok.then(|| {
                    let bytes: Vec<u8> = id
                        .iter()
                        .take_while(|&&c| c != 0)
                        .map(|&c| c as u8)
                        .collect();
                    String::from_utf8_lossy(&bytes).to_uppercase()
                });
                let index = bus.and_then(|b| {
                    (0..all).find(|&i| {
                        nvml.device_by_index(i)
                            .and_then(|d| d.pci_info())
                            .is_ok_and(|p| {
                                p.bus_id
                                    .to_uppercase()
                                    .ends_with(&b[b.len().saturating_sub(12)..])
                            })
                    })
                });
                out.push((ordinal as usize, index.unwrap_or(ordinal as u32)));
            }
            return out;
        }
    }
    cards_without_driver_count(cfg!(feature = "gpu"), all)
}

/// The cards listed when the driver gives no count, from `nvml_count` NVML cards.
///
/// A build with the driver lists none: the driver fails to count when no card is visible to
/// the process, and NVML lists every card of the machine whatever the process sees.
/// A build without it numbers the NVML cards in their own order.
fn cards_without_driver_count(with_driver: bool, nvml_count: u32) -> Vec<(usize, u32)> {
    match with_driver {
        true => Vec::new(),
        false => (0..nvml_count).map(|i| (i as usize, i)).collect(),
    }
}

/// How many cards this process can open: the ones NVML lists and the process sees on an
/// NVIDIA runtime, the runtime's own count otherwise.
pub fn card_count() -> usize {
    #[cfg(feature = "gpu")]
    if !crate::tensor::gpu_runtime::only_nvidia_cards() {
        use crate::tensor::gpu_runtime::driver::result as cu;
        if crate::tensor::cuda::runtime::require().is_err() || cu::init().is_err() {
            return 0;
        }
        return cu::device::get_count().unwrap_or(0).max(0) as usize;
    }
    nvml_wrapper::Nvml::init().map_or(0, |nvml| visible_cards(&nvml).len())
}

#[cfg(test)]
mod uncounted_tests {
    use super::cards_without_driver_count;

    /// A build with the driver lists no card when the driver cannot count any, though NVML
    /// lists the machine's cards.
    #[test]
    fn a_driver_that_counts_no_card_lists_none() {
        assert!(cards_without_driver_count(true, 2).is_empty());
    }

    /// A build without the driver numbers the NVML cards in their order.
    #[test]
    fn a_build_without_the_driver_lists_the_nvml_cards() {
        assert_eq!(cards_without_driver_count(false, 2), vec![(0, 0), (1, 1)]);
    }
}
