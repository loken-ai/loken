//! The calibration of the boundaries of a cut pipeline, run between requests.
//!
//! A thread takes the model lock for 1 run of the calibration at a time, while no request runs.
//! A run gives way before its next forward once a request arrives, and keeps nothing.
//! A request that arrives during a run waits for 1 forward of it at most.
//! After each run the resident KV and what the engine records of it are dropped.

use super::LlmEngine;
use crate::inference::engine::pipeline_head::CalibrationStep;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

impl LlmEngine {
    /// Starts the thread that runs the boundary calibration `id` of the loaded pipeline head
    /// between requests.
    pub(super) fn calibrate_boundaries_between_requests(&self, id: u64) {
        // The thread keeps the engine's model only for the length of a run.
        let state = Arc::downgrade(&self.model_state);
        let sessions = Arc::downgrade(&self.sessions);
        let active = Arc::clone(&self.active);
        let spawned = std::thread::Builder::new()
            .name("boundary-calibration".to_string())
            .spawn(move || {
                steps_between_requests(&active, || {
                    let (state, sessions) = (state.upgrade()?, sessions.upgrade()?);
                    let mut guard = state.blocking_lock();
                    if super::batching::busy(&active) {
                        return Some(CalibrationStep::Yielded);
                    }
                    let loaded = guard.as_mut()?;
                    let yielded = || super::batching::busy(&active);
                    let step = loaded.model.calibration_step(id, &yielded)?;
                    super::routing_steps::forget_resident(loaded);
                    sessions.blocking_lock().clear();
                    Some(step)
                })
            });
        if let Err(e) = spawned {
            tracing::warn!("boundary calibration thread: {e}; boundaries keep every value");
        }
    }
}

/// Calls `step` each time no request counted in `active` runs, until it returns `None` or
/// [`CalibrationStep::Done`].
fn steps_between_requests(active: &AtomicUsize, mut step: impl FnMut() -> Option<CalibrationStep>) {
    loop {
        super::batching::wait_idle(active);
        match step() {
            Some(CalibrationStep::Ran | CalibrationStep::Yielded) => {}
            Some(CalibrationStep::Done) | None => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::engine::llm_engine::batching::{busy, ActiveRequest};
    use crate::inference::engine::llm_engine::Fidelity;
    use crate::inference::engine::model_backend::ModelBackend;
    use crate::inference::engine::pipeline_head::{kept_forms, PipelineHeadBackend};
    use crate::inference::generic_transformer::tiny_model;
    use crate::inference::place::layer_executor::HeteroPlan;
    use crate::tensor::{Device, Tensor};

    const LAYERS: usize = 4;

    fn row(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// The layers `[from, to)` of the model at `path`, read alone.
    fn share(
        path: &std::path::Path,
        from: usize,
        to: usize,
    ) -> crate::inference::generic_transformer::GenericHeteroTransformer {
        let plan = HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0)
            .shifted(from, LAYERS);
        let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
        let bytes = g.mmap.clone();
        crate::inference::generic_transformer::GenericHeteroTransformer::from_gguf(
            g.content,
            &bytes[..],
            &std::collections::HashMap::new(),
            &plan,
        )
        .unwrap()
    }

    /// A request admitted while the calibration runs is served before the calibration ends,
    /// from an empty cache, as the whole model serves it.
    /// The calibration then resumes and ends.
    #[test]
    fn a_request_during_the_calibration_is_served_without_waiting_for_it() {
        let path = tiny_model::write("calibrate-yield", LAYERS);
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        // The tail tells each boundary it runs, and takes its time over it.
        let (at_tail, boundaries) = std::sync::mpsc::channel::<()>();
        let mut tail = share(&path, 2, LAYERS);
        let server = std::thread::spawn(move || {
            let mut pace = move |_: &crate::distributed::wire::FrameHeader| {
                let _ = at_tail.send(());
                std::thread::sleep(std::time::Duration::from_millis(20));
                Ok(())
            };
            crate::inference::serve::pipeline_segment::serve_paced(
                &mut tail, None, listener, &mut pace,
            )
            .unwrap();
        });
        let mut head = match PipelineHeadBackend::connect(share(&path, 0, 2), addr, 2) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        let vocab = tiny_model::VOCAB as u32;
        let text: Vec<u32> = (0..48u32).map(|i| (i * 7 + 3) % vocab).collect();
        head.size_boundaries(Fidelity::Fast, Some(text), "calibrate-yield".into());
        let id = head
            .calibration_pending()
            .expect("the lossy forms wait for a calibration");
        let head = Arc::new(std::sync::Mutex::new(head));
        let active = Arc::new(AtomicUsize::new(0));
        let calibrating = {
            let (head, active) = (Arc::clone(&head), Arc::clone(&active));
            std::thread::spawn(move || {
                steps_between_requests(&active, || {
                    let mut head = head.lock().unwrap();
                    if busy(&active) {
                        return Some(CalibrationStep::Yielded);
                    }
                    head.calibration_step(id, &|| busy(&active))
                })
            })
        };
        // A request arrives once the calibration's first boundary reached the tail.
        boundaries.recv().unwrap();
        let admitted = ActiveRequest::enter(&active);
        let prompt = [1u32, 4, 2, 9, 3, 5];
        let x = Tensor::from_vec(prompt.to_vec(), (1usize, prompt.len()), &Device::Cpu).unwrap();
        let (got, pending) = {
            let mut head = head.lock().unwrap();
            head.trim_kv(0);
            let got = row(&head.forward(&x, 0).unwrap());
            (got, head.calibration_pending())
        };
        drop(admitted);
        let mut whole = tiny_model::load(&path, LAYERS);
        assert_eq!(
            got,
            row(&whole.forward(&x, 0).unwrap()),
            "the request's logits"
        );
        assert_eq!(
            pending,
            Some(id),
            "the request waited for the calibration to end"
        );
        // The calibration resumes once the request is gone, and ends.
        calibrating.join().unwrap();
        assert_eq!(head.lock().unwrap().calibration_pending(), None);
        assert!(kept_forms("calibrate-yield").is_some());
        drop(boundaries);
        drop(head);
        server.join().unwrap();
        tiny_model::remove(&path);
    }

    /// A calibration step that gave way to a request stays pending, though the request is gone
    /// by the time the step reads its run's failure.
    #[test]
    fn a_step_that_gave_way_stays_pending_once_the_request_is_gone() {
        let path = tiny_model::write("calibrate-gone", LAYERS);
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let mut tail = share(&path, 2, LAYERS);
        let server = std::thread::spawn(move || {
            let mut pace = |_: &crate::distributed::wire::FrameHeader| Ok(());
            crate::inference::serve::pipeline_segment::serve_paced(
                &mut tail, None, listener, &mut pace,
            )
            .unwrap();
        });
        let mut head = match PipelineHeadBackend::connect(share(&path, 0, 2), addr, 2) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        let vocab = tiny_model::VOCAB as u32;
        let text: Vec<u32> = (0..48u32).map(|i| (i * 7 + 3) % vocab).collect();
        head.size_boundaries(Fidelity::Fast, Some(text), "calibrate-gone".into());
        let id = head
            .calibration_pending()
            .expect("the lossy forms wait for a calibration");
        // A request is there at the run's first check, and gone at every later one.
        let asked = std::cell::Cell::new(0);
        let once = || {
            asked.set(asked.get() + 1);
            asked.get() == 1
        };
        assert_eq!(
            head.calibration_step(id, &once),
            Some(CalibrationStep::Yielded)
        );
        assert_eq!(head.calibration_pending(), Some(id));
        drop(head);
        server.join().unwrap();
        tiny_model::remove(&path);
    }
}
