pub mod embedder;
pub mod error;
pub mod manager;
pub mod store;
pub mod text;

pub use embedder::Embedder;
#[cfg(feature = "onnx")]
pub use embedder::onnx_embedder::{
    OnnxEmbedderConfig, OnnxEmbeddingGemma2, DEFAULT_HF_REPO, FALLBACK_PUBLIC_HF_REPO,
};
pub use error::{CogCacheError, Result};
pub use manager::CogCacheManager;
pub use store::{
    AdaptiveSpan, CogCacheConfig, CogCacheStore, L2Thread, L3ChunkEntry, L3NeighborSpan,
    L3SearchHit, StoreStats,
};
pub use text::{fine_chunk_text, quantize_int8};

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyEmbedder;
    impl Embedder for DummyEmbedder {
        fn dim(&self) -> usize {
            768
        }
        fn encode(&self, texts: &[&str], _is_query: bool) -> Result<Vec<Vec<f32>>> {
            // Simple deterministic bag-of-trigrams hash into 768d so cosine similarity reflects overlap.
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                let mut v = vec![0.0f32; 768];
                let bytes = t.to_lowercase().into_bytes();
                for w in bytes.windows(3) {
                    let h = ((w[0] as usize) * 31 + (w[1] as usize) * 131 + (w[2] as usize) * 17) % 768;
                    v[h] += 1.0;
                }
                out.push(v);
            }
            Ok(out)
        }
    }

    #[test]
    fn test_fts5_bm25_and_l2_l3_roundtrip() {
        let store = CogCacheStore::open_in_memory(CogCacheConfig::default(), None).unwrap();
        store
            .upsert_l2_thread(
                "rust-sql",
                "Zero-Copy SQL Parser",
                "CURRENT FINAL: batch_queue_limit=720",
                "active",
                "p0",
                &["batch_queue_limit=720".into()],
                1,
            )
            .unwrap();

        let mut chunks = Vec::new();
        for i in 0..500 {
            chunks.push((
                format!("2026-12-15T00:00:00Z INFO worker=1 step={i:06} status=ok"),
                (i * 20) as i64,
            ));
        }
        chunks.push((
            "2026-12-15T04:12:33Z FATAL [notify-push] kernel panic code=FATAL_DEEP_49665 action=abort"
                .to_string(),
            10_000,
        ));
        store
            .ingest_l3_chunks(&chunks, "archive:notify-push-build-019", "notify-push", false, false)
            .unwrap();

        let hits = store
            .l3_search("archive:notify-push-build-019 FATAL error code", 5, "bm25", 200)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].text.contains("FATAL_DEEP_49665"), "top hit was: {}", hits[0].text);

        let nb = store.l3_read_neighbors(hits[0].cid, 2, 0, 4000).unwrap();
        assert_eq!(nb.chunks.len(), 3);
        let l2 = store.search_l2("batch_queue_limit rust-sql", 3).unwrap();
        assert_eq!(l2.len(), 1);
        assert_eq!(l2[0].slug, "rust-sql");
    }

    #[test]
    fn test_memory_fifo_eviction_and_snapshot_restore() {
        let mut cfg = CogCacheConfig::default();
        cfg.l3_max_mb = 0.5;
        cfg.l3_high_watermark = 1.10;
        cfg.l3_low_watermark = 0.90;
        let store = CogCacheStore::open_in_memory(cfg.clone(), Some(std::sync::Arc::new(DummyEmbedder))).unwrap();
        store
            .upsert_l2_thread("pinned-l2", "Pinned Thread", "Critical constraint", "active", "p0", &[], 1)
            .unwrap();

        let mut chunks = Vec::new();
        for i in 0..1200 {
            chunks.push((
                format!("Event #{i:05} alpha={} beta={} unique_payload_{i:06x}", i % 97, i * 13),
                (i * 15) as i64,
            ));
        }
        store.ingest_l3_chunks(&chunks, "stream", "", false, true).unwrap();
        let before = store.used_bytes().unwrap();
        assert!(before > 550_000, "expected >0.55 MB before eviction, got {}", before);

        let evicted = store.evict_fifo_if_needed(200).unwrap();
        assert!(evicted > 0, "expected FIFO eviction to run");
        let after = store.used_bytes().unwrap();
        assert!(after < before, "expected live RAM to shrink: {} -> {}", before, after);

        let st = store.stats().unwrap();
        assert_eq!(st.l2_threads, 1, "L2 must be exempt from FIFO eviction");

        // Serialize -> Deserialize roundtrip!
        let snap = store.snapshot_bytes().unwrap();
        assert!(!snap.is_empty());
        let restored = CogCacheStore::from_snapshot(&snap, cfg, Some(std::sync::Arc::new(DummyEmbedder))).unwrap();
        assert_eq!(restored.stats().unwrap().l2_threads, 1);
        assert_eq!(restored.stats().unwrap().l3_chunks, st.l3_chunks);
    }
}
