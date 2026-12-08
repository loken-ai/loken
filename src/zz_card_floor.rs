//! The check that runs after every other test of the library on one thread: once the tests have
//! dropped their models, the process holds no card.
//!
//! Its name sorts it after every other test of the library.
//! A run filtered to one module and to this test names what that module leaves on the cards.

/// Every card is released once the pools are trimmed and the process-wide caches purged.
/// A card still held keeps a context and memory a later load cannot use.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn zz_every_card_is_released_after_the_tests() {
    use crate::inference::place::device_probe;
    // The release logs why it leaves a card held.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(
            "loken_tensor::tensor::cuda::device=debug",
        ))
        .with_test_writer()
        .try_init();
    crate::inference::engine::llm_engine::trim_cuda_pools();
    let released = crate::tensor::cuda::release_idle_cards();
    let held: Vec<usize> = (0..device_probe::card_count())
        .filter(|&card| crate::tensor::cuda::card_context_active(card))
        .collect();
    // The report opens a context on each card: it runs once the held cards are read.
    eprintln!("released: {released:?}");
    eprintln!("{}", device_probe::card_memory_report());
    assert!(
        held.is_empty(),
        "cards still held after the tests: {held:?}"
    );
}
