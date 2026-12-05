//! A cached prompt serves the API key that wrote it and no other, through the engine on the
//! small generic model.

use super::block_draft_tests::{engine_of, params};
use super::*;
use crate::inference::engine::cache_scope::CacheScope;
use crate::inference::generic_transformer::block_draft_tests::{generic_of, toy_files};

/// The band layout of the small file.
const LAYOUT: (&[u32], &[u32], &[u32]) = (&[0, 2, 0], &[1], &[1]);

/// A prompt of 6 tokens.
const PROMPT: &str = "t1 t2 t5 t3 t4 t6";

/// The prompt tokens the cache served to a streamed request made with `key`.
async fn cached_for(engine: &LlmEngine, key: &str) -> u64 {
    CacheScope::of_key(key)
        .serve(async {
            let mut rx = engine.generate_stream(PROMPT, params(3)).await.unwrap();
            while let Some(chunk) = rx.recv().await {
                chunk.unwrap();
            }
        })
        .await;
    engine
        .take_last_stream_stats()
        .unwrap()
        .cached_prompt_tokens
}

/// Key A repeats its prompt and the cache serves it.
/// Key B then sends the same prompt and the cache serves none of it.
/// Key B repeats it and the cache serves its own copy.
#[tokio::test(flavor = "multi_thread")]
async fn a_cached_prompt_serves_only_the_key_that_wrote_it() {
    let (file, _) = toy_files(LAYOUT, false);
    let (engine, _) = engine_of(generic_of(file)).await;
    assert_eq!(cached_for(&engine, "key-a").await, 0, "first read");
    assert_eq!(cached_for(&engine, "key-a").await, 6, "the repeat of key A");
    assert_eq!(
        cached_for(&engine, "key-b").await,
        0,
        "key B finds key A's prompt"
    );
    assert_eq!(cached_for(&engine, "key-b").await, 6, "the repeat of key B");
}
