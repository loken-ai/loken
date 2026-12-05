//! The token vectors of a multi-vector model, through the engine on the small generic model: each
//! token's hidden state goes through the checkpoint's head, and a page image gives one vector
//! per row its tower writes.
//!
//! The toy backend expands each image placeholder to the merged grid of its item and reads the
//! hidden states of the expanded ids, so each row a tower would write gives one vector.

use super::block_draft_tests::engine_holding;
use super::*;
use crate::inference::engine::model_backend::ModelBackend;
use crate::inference::generic_transformer::block_draft_tests::{generic_of, toy_files};
use crate::inference::model::embedding::multi_vector::MultiVector;
use crate::inference::model::reranker::head::Linear;

/// The band layout of the small file.
const LAYOUT: (&[u32], &[u32], &[u32]) = (&[0, 2, 0], &[1], &[1]);

/// The placeholder token of an image.
const SENTINEL: u32 = 5;

/// The width of the toy head's vectors.
const DIM: usize = 3;

/// The generic model of the small file, with each placeholder read as its merged grid.
struct SplicedToy(GenericBackend);

impl ModelBackend for SplicedToy {
    fn forward(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.0.forward(x, index_pos)
    }

    fn trim_kv(&mut self, new_len: usize) {
        self.0.trim_kv(new_len)
    }

    fn reset_kv_from(&mut self, keep: usize) {
        self.0.reset_kv_from(keep)
    }

    fn embed_all_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.0.embed_all_hidden(x)
    }

    fn qwen35_image_token(&self) -> Option<u32> {
        Some(SENTINEL)
    }

    fn embed_all_hidden_vision(
        &mut self,
        prompt_tokens: &[u32],
        items: &[(Tensor, (usize, usize))],
    ) -> crate::tensor::Result<Vec<Vec<f32>>> {
        let mut grids = items.iter().map(|(_, (gh, gw))| (gh / 2) * (gw / 2));
        let mut ids = Vec::new();
        for &t in prompt_tokens {
            match (t == SENTINEL).then(|| grids.next()).flatten() {
                Some(n) => ids.extend(std::iter::repeat_n(t, n)),
                None => ids.push(t),
            }
        }
        let x = Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        self.0.embed_all_hidden(&x)
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Err(self)
    }

    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        Err(self)
    }
}

/// A head that maps `hidden` values to [`DIM`], with prefixes for queries and documents.
fn head(hidden: usize) -> MultiVector {
    MultiVector {
        layers: vec![Linear {
            weight: (0..DIM * hidden)
                .map(|i| ((i * 5 % 9) as f32 - 4.0) / 4.0)
                .collect(),
            bias: None,
            rows: DIM,
            cols: hidden,
            tanh: false,
        }],
        query_prefix: Some("t7 ".into()),
        document_prefix: Some("t8 ".into()),
    }
}

/// An engine holding the spliced toy, with the toy head when `with_head`, and the head.
async fn engine(with_head: bool) -> (LlmEngine, MultiVector) {
    let (file, _) = toy_files(LAYOUT, false);
    let model = generic_of(file);
    let head = head(model.hidden_size());
    let num_layers = model.segment_layers();
    let (engine, _) = engine_holding(Box::new(SplicedToy(GenericBackend(model))), num_layers).await;
    if with_head {
        let mut guard = engine.model_state.lock().await;
        guard.as_mut().unwrap().multi_vector = Some(Arc::new(head.clone()));
    }
    (engine, head)
}

/// Whether every vector is `width` long and of unit length.
fn unit_vectors(vectors: &[Vec<f32>], width: usize) -> bool {
    vectors.iter().all(|v| {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.len() == width && (norm - 1.0).abs() < 1e-5
    })
}

/// A PNG of a small gradient.
fn png() -> Vec<u8> {
    let img = image::RgbImage::from_fn(32, 24, |x, y| {
        image::Rgb([(x * 8) as u8, (y * 10) as u8, 90])
    });
    let mut bytes = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
    bytes
}

/// Each token's vector is the head's projection of its hidden state, L2-normalised.
#[tokio::test(flavor = "multi_thread")]
async fn token_vectors_go_through_the_head() {
    let (plain, head) = engine(false).await;
    let (projected, _) = engine(true).await;
    assert!(!plain.is_multi_vector().await);
    assert!(projected.is_multi_vector().await);
    let rows = plain.generate_token_embeddings("t1 t2 t3").await.unwrap();
    let vectors = projected
        .generate_token_embeddings("t1 t2 t3")
        .await
        .unwrap();
    assert_eq!(vectors.len(), 3);
    assert!(unit_vectors(&vectors, DIM));
    // The projection is linear, so projecting a normalised row gives the same direction.
    for (row, v) in rows.iter().zip(&vectors) {
        let want = head.vector(row);
        assert!(
            want.iter().zip(v).all(|(a, b)| (a - b).abs() < 1e-5),
            "{want:?} {v:?}"
        );
    }
}

/// A multi-vector model reads a query and a document after the prefixes its checkpoint declares.
#[tokio::test(flavor = "multi_thread")]
async fn queries_and_documents_take_their_prefixes() {
    let (projected, _) = engine(true).await;
    assert_eq!(projected.multi_vector_text("t1", true).await, "t7 t1");
    assert_eq!(projected.multi_vector_text("t1", false).await, "t8 t1");
    let (plain, _) = engine(false).await;
    assert_eq!(plain.multi_vector_text("t1", true).await, "t1");
}

/// A page image gives one projected vector per row of its merged grid, beside one per token
/// of the prompt's text.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_image_gives_one_vector_per_row() {
    let (engine, _) = engine(true).await;
    let bytes = png();
    let image = crate::inference::media::image_processor::decode_image_oriented(&bytes).unwrap();
    let (_, (gh, gw)) = crate::inference::media::image_processor::preprocess_qwen35vl(
        &image,
        QWEN35_IMAGE_PREPROC,
        &Device::Cpu,
    )
    .unwrap();
    let vectors = engine
        .generate_vision_token_embeddings("t1 t5 t2".into(), vec![bytes])
        .await
        .unwrap();
    assert_eq!(vectors.len(), 2 + (gh / 2) * (gw / 2));
    assert!(unit_vectors(&vectors, DIM));
}

/// A model that splices no images refuses a page image.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_without_a_tower_reads_no_page_image() {
    let (file, _) = toy_files(LAYOUT, false);
    let (engine, _) = super::block_draft_tests::engine_of(generic_of(file)).await;
    let err = engine
        .generate_vision_token_embeddings("t1 t5".into(), vec![png()])
        .await
        .unwrap_err();
    assert!(err.contains("reads no images"), "{err}");
}

/// A batch worker that holds no request of its own.
#[cfg(feature = "gpu")]
struct IdleServer;

#[cfg(feature = "gpu")]
impl crate::inference::serve::continuous_serve::BatchedServer for IdleServer {
    fn submit_cb(
        &self,
        _prompt: Vec<u32>,
        _max_new: usize,
        _sampling: crate::inference::serve::continuous_batch::SamplingParams,
        _probe: Option<Arc<crate::request_metrics::RequestProbe>>,
        _cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
        _scope: crate::inference::engine::cache_scope::CacheScope,
    ) -> std::sync::mpsc::Receiver<crate::inference::serve::continuous_serve::CbToken> {
        std::sync::mpsc::channel().1
    }

    fn cache_tokens(&self) -> usize {
        0
    }
}

/// The generic model of the small file served by a batch worker.
/// The worker hands the model back only once `busy` is down.
#[cfg(feature = "gpu")]
struct InWorker {
    model: GenericHeteroTransformer,
    busy: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(feature = "gpu")]
impl ModelBackend for InWorker {
    fn forward(&mut self, _: &Tensor, _: usize) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!("the batch worker runs the forwards")
    }

    fn batched_server(
        &self,
    ) -> Option<Arc<dyn crate::inference::serve::continuous_serve::BatchedServer>> {
        Some(Arc::new(IdleServer))
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Err(self)
    }

    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        match self.busy.load(std::sync::atomic::Ordering::Acquire) {
            true => Err(self),
            false => Ok(Box::new(GenericBackend(self.model))),
        }
    }
}

/// A read of the token vectors waits for the requests the batch worker serves to end, then
/// reads them on the serial path.
#[cfg(feature = "gpu")]
#[tokio::test(flavor = "multi_thread")]
async fn a_read_waits_for_the_batch_worker_to_end_its_requests() {
    let (file, _) = toy_files(LAYOUT, false);
    let model = generic_of(file);
    let num_layers = model.segment_layers();
    let busy = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let backend = InWorker {
        model,
        busy: busy.clone(),
    };
    let (engine, _) = engine_holding(Box::new(backend), num_layers).await;
    let engine = Arc::new(engine);
    let request = engine.admit_request().await;
    let reading = tokio::spawn({
        let engine = engine.clone();
        async move {
            engine
                .generate_token_embeddings("t1 t2 t3")
                .await
                .map_err(|e| e.to_string())
        }
    });
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!reading.is_finished(), "the read ran beside the worker");
    assert!(engine.is_continuous().await);
    busy.store(false, std::sync::atomic::Ordering::Release);
    drop(request);
    let vectors = reading.await.unwrap().unwrap();
    assert_eq!(vectors.len(), 3);
    assert!(!engine.is_continuous().await);
}
