//! The cuBLAS workspace of a card changes while other threads multiply on the card.

use super::{matmul_f32, CudaDevice};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Tells the multiplying threads to stop when dropped, a panic included.
struct Stop(Arc<AtomicBool>);

impl Drop for Stop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Values of order 1, deterministic.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31 + seed * 17) % 97) as f32 / 48.0 - 1.0)
        .collect()
}

/// Matmuls on several threads keep their answer while another thread leases cuBLAS workspaces
/// on the card and drops the leases.
///
/// Each lease larger than the card's workspace gives the card a new handle and workspace.
/// The handle a thread multiplies with keeps its workspace while the thread holds it.
/// A replaced workspace is freed once no thread holds its handle.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn matmuls_keep_their_answer_while_the_workspace_changes() {
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no card; the change of the cuBLAS workspace is NOT covered by this run");
        return;
    };
    let side = 128usize;
    let stream = dev.stream().clone();
    let a = stream.clone_htod(&values(side * side, 1)).unwrap();
    let b = stream.clone_htod(&values(side * side, 2)).unwrap();
    let want = stream
        .clone_dtoh(&matmul_f32(&dev, &a, &b, 1, side, side, side).unwrap())
        .unwrap();
    let (a, b) = (Arc::new(a), Arc::new(b));
    let done = Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let (dev, a, b, done, want) = (
                dev.clone(),
                a.clone(),
                b.clone(),
                done.clone(),
                want.clone(),
            );
            std::thread::spawn(move || {
                let mut worst = 0f32;
                let mut outs = Vec::new();
                while !done.load(Ordering::Acquire) {
                    outs.push(matmul_f32(&dev, &a, &b, 1, side, side, side).unwrap());
                    if outs.len() == 64 {
                        let got = dev.stream().clone_dtoh(&outs[63]).unwrap();
                        outs.clear();
                        worst = got
                            .iter()
                            .zip(&want)
                            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
                            .fold(worst, f32::max);
                    }
                }
                worst
            })
        })
        .collect();
    let stop = Stop(done);
    for round in 0..400usize {
        let lease = |bytes: usize| {
            dev.lease_blas_workspace(bytes)
                .unwrap_or_else(|e| panic!("round {round}, lease of {bytes} bytes: {e}"))
        };
        let _small = lease(8 << 20);
        let _large = lease((8 + round / 4) << 20);
    }
    drop(stop);
    for worker in workers {
        let worst = worker.join().unwrap();
        assert!(worst < 1e-4, "a matmul gave another answer: {worst:e}");
    }
    dev.synchronize().unwrap();
}
