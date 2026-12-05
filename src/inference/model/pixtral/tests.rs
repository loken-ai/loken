//! The tower of a native checkpoint against the outputs of the transformers classes that
//! `scripts/mistral_large4_vision_vectors.py` writes.

use super::*;
use serde_json::Value as Json;
use std::path::{Path, PathBuf};

/// Where the tiny tower and its reference live.
fn vectors() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/pixtral/mistral_large4")
}

/// The image the reference script computes: pixel `(x, y)` is
/// `((7x + 3y) % 256, (x * y) % 256, (5x + 10y) % 256)`.
fn computed_image(width: u32, height: u32) -> image::RgbImage {
    image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([
            ((7 * x + 3 * y) % 256) as u8,
            ((x * y) % 256) as u8,
            ((5 * x + 10 * y) % 256) as u8,
        ])
    })
}

fn floats(v: &Json, key: &str) -> Vec<f32> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key}: missing"))
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn dims(v: &Json, key: &str) -> Vec<usize> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key}: missing"))
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn values(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(crate::tensor::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(f64::MIN_POSITIVE)
}

/// The largest difference over the largest magnitude of `want`.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want
        .iter()
        .fold(0f32, |m, x| m.max(x.abs()))
        .max(f32::MIN_POSITIVE);
    got.iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

/// The tower's outputs over the reference's pixels, and its pixels over the computed image,
/// against `reference`.
///
/// The tower is F32 on both sides: its hidden state and its rows agree within `tolerance` of
/// their largest magnitude.
/// The pixels come from 2 bicubic resamplers: they agree in direction.
fn check(name: &str, tower: &PixtralVision, reference: &Json, tolerance: f32) {
    let [width, height] = dims(reference, "image")[..] else {
        panic!("{name}: image size");
    };
    let shape = dims(reference, "pixels_shape");
    let want_pixels = floats(reference, "pixels");

    let (pixels, _, _) = tower
        .preprocess(&computed_image(width as u32, height as u32))
        .unwrap();
    assert_eq!(pixels.dims(), shape.as_slice(), "{name}: pixel shape");
    let got_pixels = values(&pixels);
    let pixel_cos = cosine(&got_pixels, &want_pixels);
    eprintln!(
        "{name}: pixels cosine {pixel_cos:.6} relative {:.2e}",
        relative(&got_pixels, &want_pixels)
    );
    assert!(pixel_cos >= 0.999, "{name}: pixels cosine {pixel_cos}");

    let reference_pixels = Tensor::from_vec_f32(want_pixels, shape).unwrap();
    let (hidden, rows, grid) = tower.forward_hidden(&reference_pixels).unwrap();
    let want_grid = dims(reference, "grid");
    assert_eq!([grid.0, grid.1], want_grid[..], "{name}: grid");
    assert_eq!(
        hidden.dims(),
        dims(reference, "hidden_shape").as_slice(),
        "{name}: hidden shape"
    );
    assert_eq!(
        rows.dims(),
        dims(reference, "rows_shape").as_slice(),
        "{name}: rows shape"
    );
    for (what, got, want) in [
        ("hidden", values(&hidden), floats(reference, "hidden")),
        ("rows", values(&rows), floats(reference, "rows")),
    ] {
        let (cos, rel) = (cosine(&got, &want), relative(&got, &want));
        eprintln!("{name}: {what} cosine {cos:.8} relative {rel:.2e}");
        assert!(rel <= tolerance, "{name}: {what} relative {rel}");
    }
    assert_eq!(
        values(tower.img_break()),
        floats(reference, "break"),
        "{name}: the break row"
    );
}

/// The tiny tower stored as the release stores it gives the outputs of `PixtralVisionModel`
/// and `MistralLarge4MultiModalProjector` over the same pixels.
#[test]
fn a_checkpoint_tower_matches_the_reference() {
    let reference: Json =
        serde_json::from_str(&std::fs::read_to_string(vectors().join("reference.json")).unwrap())
            .unwrap();
    let tower = PixtralVision::from_checkpoint(&vectors(), &Device::Cpu).unwrap();
    check("tiny", &tower, &reference, 1e-4);
}

/// The rows of an image reach the text stream a grid row at a time, a break row between grid
/// rows: the layout the processor writes as `[IMG]` and `[IMG_BREAK]` tokens, closed by the
/// `[IMG_END]` token of the prompt.
#[test]
fn the_rows_of_an_image_are_broken_by_grid_row() {
    let reference: Json =
        serde_json::from_str(&std::fs::read_to_string(vectors().join("reference.json")).unwrap())
            .unwrap();
    let tower = PixtralVision::from_checkpoint(&vectors(), &Device::Cpu).unwrap();
    let [width, height] = dims(&reference, "image")[..] else {
        panic!("image size");
    };
    let embeds = tower
        .encode_image_with_breaks(&computed_image(width as u32, height as u32))
        .unwrap();
    let [down, across] = dims(&reference, "grid")[..] else {
        panic!("grid");
    };
    let proj = tower.embedding_width();
    assert_eq!(embeds.dims(), [1, down * across + down - 1, proj]);
    let all = values(&embeds);
    let brk = values(tower.img_break());
    for r in 0..down - 1 {
        let at = ((r + 1) * across + r) * proj;
        assert_eq!(all[at..at + proj], brk[..], "break after grid row {r}");
    }
}

/// The image opens the last user turn: the system turn and the earlier turns stay before it.
#[test]
fn the_image_opens_the_last_user_turn() {
    use crate::inference::engine::model_backend::pixtral_splice;
    // The tekken control ids: 1 <s>, 2 </s>, 3 [INST], 4 [/INST], 13 [IMG_END],
    // 17 [SYSTEM_PROMPT], 18 [/SYSTEM_PROMPT].
    // <s> [SYSTEM_PROMPT] 100 [/SYSTEM_PROMPT] [INST] 101 [/INST] 102 </s> [INST] 103 104 [/INST]
    let prompt = [1, 17, 100, 18, 3, 101, 4, 102, 2, 3, 103, 104, 4];
    assert_eq!(
        pixtral_splice(&prompt),
        (
            vec![1, 17, 100, 18, 3, 101, 4, 102, 2, 3],
            vec![13, 103, 104, 4]
        )
    );
    // A raw prompt takes `<s>[INST]` before the image and `[/INST]` after its text.
    assert_eq!(
        pixtral_splice(&[1, 103, 104]),
        (vec![1, 3], vec![13, 103, 104, 4])
    );
    assert_eq!(pixtral_splice(&[3, 103, 4]), (vec![1, 3], vec![13, 103, 4]));
}

/// The released tower gives the outputs of the transformers classes over the same pixels.
///
/// The reference is written by `scripts/mistral_large4_vision_vectors.py released`.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs the released checkpoint in the model store"
)]
fn the_released_tower_matches_the_reference() {
    const REPO: &str = "models--mistralai--Mistral-Large-4-1T-A52B";
    let Some(snapshot) = crate::inference::load::hf_config::tests::speech_snapshot_of(REPO) else {
        eprintln!("the released checkpoint is not in the test store");
        return;
    };
    let reference: Json = serde_json::from_str(
        &std::fs::read_to_string(crate::test_reference("mistral_large4", "vision.json")).unwrap(),
    )
    .unwrap();
    assert!(
        checkpoint_has_tower(&snapshot),
        "the release declares a tower"
    );
    let tower = PixtralVision::from_checkpoint(&snapshot, &Device::Cpu).unwrap();
    check("released", &tower, &reference, 1e-3);
}
