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

    #[test]
    fn test_l2_crud_lifecycle_and_directory_filtering() {
        let store = CogCacheStore::open_in_memory(CogCacheConfig::default(), None).unwrap();
        store
            .upsert_l2_thread("stage1", "Stage 1 SFT", "old champion 49.0", "active", "p1", &["best=49.0".into()], 1)
            .unwrap();
        store
            .upsert_l2_thread("stage15", "Stage 15B SLERP", "new champion 53.82", "pinned", "p0", &["best=53.82".into()], 15)
            .unwrap();

        let got = store.get_l2_thread("stage15").unwrap().expect("stage15 exists");
        assert_eq!(got.title, "Stage 15B SLERP");
        assert_eq!(got.updated_seq, 15);
        assert!(store.get_l2_thread("missing").unwrap().is_none());

        // Supersede stage1 -> hidden from active L1 directory, still searchable when active_only=false
        assert!(store.set_l2_status("stage1", "superseded").unwrap());
        assert!(!store.set_l2_status("missing", "archived").unwrap());

        let dir_active = store.render_l1_directory().unwrap();
        assert!(dir_active.contains("stage15"));
        assert!(!dir_active.contains("stage1`"));

        let dir_all = store.render_l1_directory_filtered(false, None).unwrap();
        assert!(dir_all.contains("stage1`"));
        assert!(dir_all.contains("stage15"));

        let dir_cap = store.render_l1_directory_filtered(false, Some(1)).unwrap();
        assert!(dir_cap.contains("stage15"));
        assert!(!dir_cap.contains("stage1`"));

        let hist = store.search_l2_filtered("champion", 5, false).unwrap();
        assert_eq!(hist.len(), 2);
        let active = store.search_l2_filtered("champion", 5, true).unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].slug, "stage15");

        // Symmetric delete cleans both l2_threads and l2_fts
        assert!(store.delete_l2_thread("stage1").unwrap());
        assert!(!store.delete_l2_thread("stage1").unwrap());
        assert!(store.get_l2_thread("stage1").unwrap().is_none());
        let after_del = store.search_l2("stage1 old champion 49.0", 5).unwrap();
        assert!(after_del.iter().all(|t| t.slug != "stage1"));
    }

    #[test]
    fn test_l3_dedup_recency_ref_prefix_and_telemetry() {
        let mut cfg = CogCacheConfig::default();
        cfg.dedup_chunks = true;
        let store = CogCacheStore::open_in_memory(cfg, Some(std::sync::Arc::new(DummyEmbedder))).unwrap();

        let dup_batch = vec![
            ("champion score report metric=47.21 stage=stock".to_string(), 0),
            ("champion   score   report   metric=47.21   stage=stock".to_string(), 10), // whitespace-normalized dup
        ];
        let added1 = store.ingest_l3_chunks(&dup_batch, "turn:01", "", false, true).unwrap();
        assert_eq!(added1, 1);

        // Re-ingesting identical text across calls must skip insert & increment dedup_skipped
        let added2 = store
            .ingest_l3_chunks(&[("champion score report metric=47.21 stage=stock".to_string(), 20)], "turn:02", "", false, true)
            .unwrap();
        assert_eq!(added2, 0);

        // Ingest filler chunks then a newer champion score report
        let filler: Vec<(String, i64)> = (0..20)
            .map(|i| (format!("intermediate training step={i} loss=0.{i:03} kl=0.02"), (i * 10) as i64))
            .collect();
        store.ingest_l3_chunks(&filler, "turn:05", "", false, true).unwrap();
        store
            .ingest_l3_chunks(
                &[("champion score report metric=53.82 stage=15b".to_string(), 500)],
                "turn:15",
                "",
                false,
                true,
            )
            .unwrap();

        // With recency_weight > 0, newer turn:15 outranks older turn:01 on identical query keywords
        let hits = store
            .l3_search_opts("champion score report metric", 2, "hybrid", 200, Some(0.40), None)
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits[0].text.contains("53.82"), "expected latest chunk first, got: {}", hits[0].text);

        // ref_prefix scopes cleanly
        let scoped = store
            .l3_search_opts("champion score report", 5, "hybrid", 200, Some(0.20), Some("turn:01"))
            .unwrap();
        assert_eq!(scoped.len(), 1);
        assert!(scoped[0].text.contains("47.21"));

        // Adaptive search honors ref_prefix & recency_weight
        let spans = store
            .search_adaptive_opts("champion score report", "hybrid", Some(4), Some(0), Some(4000), Some(false), false, Some(0.40), Some("turn:15"))
            .unwrap();
        assert_eq!(spans.len(), 1);
        assert!(spans[0].text.contains("53.82"));

        // Zero-hit search increments search_zero_hits
        let empty = store.l3_search("zzzznonexistentxyzzy99999", 5, "bm25", 200).unwrap();
        assert!(empty.is_empty());

        let st = store.stats().unwrap();
        assert_eq!(st.dedup_skipped, 2);
        assert!(st.search_calls >= 4);
        assert!(st.search_zero_hits >= 1);
        assert!(st.avg_ingest_ms >= 0.0);
        assert!(st.avg_search_ms >= 0.0);
    }

    #[test]
    fn test_pr_review_fixes_whitespace_pin_promotion_ref_prefix_scale_and_defaults() {
        // 1. Default derives for downstream Rust callers
        let def_stats = StoreStats::default();
        assert_eq!(def_stats.l3_chunks, 0);
        let def_l2 = L2Thread::default();
        assert!(def_l2.slug.is_empty());

        // 2. Trailing whitespace hashes identically to trimmed text
        assert_eq!(
            text::normalize_content_hash("foo bar"),
            text::normalize_content_hash("  foo   bar \n\t ")
        );

        // 3. Re-ingesting duplicate with pinned=true promotes existing chunk so FIFO cannot evict it
        let mut cfg = CogCacheConfig::default();
        cfg.dedup_chunks = true;
        cfg.l3_max_mb = 0.08;
        cfg.l3_high_watermark = 1.01;
        cfg.l3_low_watermark = 0.50;
        let store = CogCacheStore::open_in_memory(cfg, Some(std::sync::Arc::new(DummyEmbedder))).unwrap();
        assert_eq!(
            store
                .ingest_l3_chunks(&[("critical pinned secret alpha_999".to_string(), 0)], "turn:01", "", false, true)
                .unwrap(),
            1
        );
        // Re-ingest exact same chunk with trailing newline & pinned=true -> dedup skips insert AND promotes pinned=1
        assert_eq!(
            store
                .ingest_l3_chunks(&[("critical pinned secret alpha_999 \n".to_string(), 10)], "turn:02", "", true, true)
                .unwrap(),
            0
        );

        // 4. Push 100 matching chunks under turn:99 (crowding out global top-60!) and verify
        //    ref_prefix="turn:01" still retrieves turn:01 in bm25, dense, hybrid, AND multihop!
        store
            .ingest_l3_chunks(
                &[("VAR target_alpha = link_beta_01 shared_query_needle".to_string(), 20)],
                "turn:01",
                "",
                true,
                true,
            )
            .unwrap();
        let mut crowd = Vec::new();
        for i in 0..100 {
            crowd.push((
                format!("shared_query_needle link_beta_01 crowd_entry_{i:04} extra_token_{i}"),
                (100 + i * 10) as i64,
            ));
        }
        store.ingest_l3_chunks(&crowd, "turn:99", "", false, true).unwrap();

        for mode in ["bm25", "dense", "hybrid"] {
            let scoped = store
                .l3_search_opts("shared_query_needle", 5, mode, 200, Some(0.0), Some("turn:01"))
                .unwrap();
            assert!(
                !scoped.is_empty(),
                "ref_prefix='turn:01' returned 0 hits in mode={mode} when >60 later chunks matched"
            );
            assert!(
                scoped.iter().all(|h| h.r#ref.starts_with("turn:01")),
                "ref_prefix leaked in mode={mode}"
            );
        }

        // Multihop must also strictly obey ref_prefix="turn:01" (never pull link_beta_01 from turn:99)
        let spans = store
            .search_adaptive_opts(
                "target_alpha shared_query_needle",
                "hybrid",
                Some(4),
                Some(0),
                Some(4000),
                Some(false),
                true,
                Some(0.0),
                Some("turn:01"),
            )
            .unwrap();
        assert!(!spans.is_empty());
        assert!(
            spans.iter().all(|s| s.r#ref.starts_with("turn:01")),
            "multihop leaked unrelated ref: {:?}",
            spans
        );

        // FIFO eviction must preserve the promoted pinned chunk
        let _ = store.evict_fifo_if_needed(50).unwrap();
        let still_there = store
            .l3_search_opts("critical pinned secret alpha_999", 3, "bm25", 200, None, Some("turn:01"))
            .unwrap();
        assert!(!still_there.is_empty(), "promoted pinned chunk was evicted!");
    }
}
