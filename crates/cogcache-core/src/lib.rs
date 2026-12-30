pub mod embedder;
pub mod error;
pub mod manager;
pub mod store;
pub mod text;
pub mod toolkit;

pub use embedder::Embedder;
#[cfg(feature = "onnx")]
pub use embedder::onnx_embedder::{
    OnnxEmbedderConfig, OnnxEmbeddingGemma2, DEFAULT_HF_REPO, FALLBACK_PUBLIC_HF_REPO,
};
pub use error::{CogCacheError, Result};
pub use manager::CogCacheManager;
pub use store::{
    ChunkEntry, CogCacheConfig, CogCacheStore, ExpandSpan, IngestOptions, Note, NoteOptions,
    SearchHit, SearchOptions, StoreStats,
};
pub use text::{fine_chunk_text, quantize_int8};
pub use toolkit::{CogCacheToolKit, ToolKitConfig, ToolKitStats};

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
    fn test_fts5_bm25_notes_and_expand_roundtrip() {
        let store = CogCacheStore::open_in_memory(CogCacheConfig::default(), None).unwrap();
        let constraints = vec!["batch_queue_limit=720".to_string()];
        store
            .set_note(
                "rust-sql",
                "Zero-Copy SQL Parser",
                "CURRENT FINAL: batch_queue_limit=720",
                NoteOptions {
                    constraints: &constraints,
                    priority: "p0",
                    status: "active",
                    updated_seq: 1,
                },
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
            .ingest_chunks(
                &chunks,
                IngestOptions {
                    source: "archive:notify-push-build-019",
                    thread_id: "notify-push",
                    pinned: false,
                    embed: false,
                    ..Default::default()
                },
            )
            .unwrap();

        let hits = store
            .search(
                "archive:notify-push-build-019 FATAL error code",
                SearchOptions {
                    top_k: 5,
                    mode: "bm25",
                    snippet_chars: 200,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].text.contains("FATAL_DEEP_49665"), "top hit was: {}", hits[0].text);
        assert_eq!(hits[0].cid, hits[0].cid_lo);
        assert_eq!(hits[0].cid, hits[0].cid_hi);

        let nb = store.expand(hits[0].cid, 2, 0, 4000).unwrap();
        assert_eq!(nb.chunks.len(), 3);

        let notes = store.search_notes("batch_queue_limit rust-sql", false, Some(3)).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].key, "rust-sql");
    }

    #[test]
    fn test_auto_fifo_eviction_and_snapshot_restore() {
        let mut cfg = CogCacheConfig::default();
        cfg.max_mb = 0.5;
        cfg.high_watermark = 1.10;
        cfg.low_watermark = 0.90;
        let store =
            CogCacheStore::open_in_memory(cfg.clone(), Some(std::sync::Arc::new(DummyEmbedder))).unwrap();
        store
            .set_note(
                "pinned-note",
                "Pinned Note",
                "Critical constraint",
                NoteOptions {
                    priority: "p0",
                    status: "active",
                    updated_seq: 1,
                    ..Default::default()
                },
            )
            .unwrap();

        let mut chunks = Vec::new();
        for i in 0..1200 {
            chunks.push((
                format!("Event #{i:05} alpha={} beta={} unique_payload_{i:06x}", i % 97, i * 13),
                (i * 15) as i64,
            ));
        }
        // Ingesting beyond max_mb * high_watermark automatically enforces amortized FIFO eviction!
        store
            .ingest_chunks(
                &chunks,
                IngestOptions {
                    source: "stream",
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();

        let st = store.stats().unwrap();
        assert!(st.evicted_rows > 0, "expected automatic FIFO eviction during ingest");
        assert!(st.evict_runs >= 1);
        assert_eq!(st.notes, 1, "Working notes must be exempt from FIFO eviction");

        // Manual eviction remains safe and idempotent when already below watermark
        let extra = store.evict_if_needed(200).unwrap();
        assert_eq!(extra, 0);

        // Serialize -> Deserialize roundtrip!
        let snap = store.snapshot().unwrap();
        assert!(!snap.is_empty());
        let restored =
            CogCacheStore::from_snapshot(&snap, cfg, Some(std::sync::Arc::new(DummyEmbedder))).unwrap();
        assert_eq!(restored.stats().unwrap().notes, 1);
        assert_eq!(restored.stats().unwrap().chunks, st.chunks);
    }

    #[test]
    fn test_notes_crud_lifecycle_listing_and_render_overflow() {
        let store = CogCacheStore::open_in_memory(CogCacheConfig::default(), None).unwrap();
        let c1 = vec!["best=49.0".to_string()];
        let c2 = vec!["best=53.82".to_string()];
        store
            .set_note(
                "stage1",
                "Stage 1 SFT",
                "old champion 49.0",
                NoteOptions {
                    constraints: &c1,
                    priority: "p1",
                    status: "active",
                    updated_seq: 1,
                },
            )
            .unwrap();
        store
            .set_note(
                "stage15",
                "Stage 15B SLERP",
                "new champion 53.82",
                NoteOptions {
                    constraints: &c2,
                    priority: "p0",
                    status: "pinned",
                    updated_seq: 15,
                },
            )
            .unwrap();
        store
            .set_note(
                "stage16",
                "Stage 16 Eval",
                "verification run complete",
                NoteOptions {
                    priority: "p2",
                    status: "active",
                    updated_seq: 16,
                    ..Default::default()
                },
            )
            .unwrap();

        let got = store.get_note("stage15").unwrap().expect("stage15 exists");
        assert_eq!(got.title, "Stage 15B SLERP");
        assert_eq!(got.updated_seq, 15);
        assert!(store.get_note("missing").unwrap().is_none());

        // Supersede stage1 -> hidden from active render_notes, still searchable when active_only=false
        assert!(store.set_note_status("stage1", "superseded").unwrap());
        assert!(!store.set_note_status("missing", "archived").unwrap());

        let dir_active = store.render_notes(true, Some(16)).unwrap();
        assert!(dir_active.contains("stage15"));
        assert!(dir_active.contains("stage16"));
        assert!(!dir_active.contains("`stage1`"));

        // Overflow hint when max_items truncates
        let dir_cap = store.render_notes(true, Some(1)).unwrap();
        assert!(dir_cap.contains("stage15"));
        assert!(!dir_cap.contains("stage16"));
        assert!(dir_cap.contains("(+1 more active notes"), "missing overflow hint: {dir_cap}");

        // Unlimited render with None or Some(0)
        let dir_all = store.render_notes(false, None).unwrap();
        assert!(dir_all.contains("`stage1`"));
        assert!(dir_all.contains("stage15"));
        assert!(dir_all.contains("stage16"));
        assert!(!dir_all.contains("more"));

        // Empty query lists all matching notes ordered by priority/recency
        let all_notes = store.search_notes("", false, None).unwrap();
        assert_eq!(all_notes.len(), 3);
        assert_eq!(all_notes[0].key, "stage15");

        let active_listed = store.search_notes("", true, None).unwrap();
        assert_eq!(active_listed.len(), 2);
        assert!(active_listed.iter().all(|n| n.key != "stage1"));

        let limited_listed = store.search_notes("", false, Some(2)).unwrap();
        assert_eq!(limited_listed.len(), 2);

        // Keyword search respects active_only
        let hist = store.search_notes("champion", false, Some(5)).unwrap();
        assert_eq!(hist.len(), 2);
        let active = store.search_notes("champion", true, Some(5)).unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].key, "stage15");

        // Symmetric delete cleans both l2_threads and l2_fts
        assert!(store.delete_note("stage1").unwrap());
        assert!(!store.delete_note("stage1").unwrap());
        assert!(store.get_note("stage1").unwrap().is_none());
        let after_del = store.search_notes("stage1 old champion 49.0", false, Some(5)).unwrap();
        assert!(after_del.iter().all(|t| t.key != "stage1"));
    }

    #[test]
    fn test_dedup_recency_source_prefix_window_and_telemetry() {
        let mut cfg = CogCacheConfig::default();
        cfg.dedup_chunks = true;
        let store = CogCacheStore::open_in_memory(cfg, Some(std::sync::Arc::new(DummyEmbedder))).unwrap();

        let dup_batch = vec![
            ("champion score report metric=47.21 stage=stock".to_string(), 0),
            ("champion   score   report   metric=47.21   stage=stock".to_string(), 10), // whitespace-normalized dup
        ];
        let added1 = store
            .ingest_chunks(
                &dup_batch,
                IngestOptions {
                    source: "turn:01",
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(added1, 1);

        // Re-ingesting identical text across calls must skip insert & increment dedup_skipped
        let added2 = store
            .ingest_chunks(
                &[("champion score report metric=47.21 stage=stock".to_string(), 20)],
                IngestOptions {
                    source: "turn:02",
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(added2, 0);

        // Ingest filler chunks then a newer champion score report
        let filler: Vec<(String, i64)> = (0..20)
            .map(|i| (format!("intermediate training step={i} loss=0.{i:03} kl=0.02"), (i * 10) as i64))
            .collect();
        store
            .ingest_chunks(
                &filler,
                IngestOptions {
                    source: "turn:05",
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();
        store
            .ingest_chunks(
                &[("champion score report metric=53.82 stage=15b".to_string(), 500)],
                IngestOptions {
                    source: "turn:15",
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();

        // With recency_weight > 0, newer turn:15 outranks older turn:01 on identical query keywords
        let hits = store
            .search(
                "champion score report metric",
                SearchOptions {
                    top_k: 2,
                    recency_weight: Some(0.40),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits[0].text.contains("53.82"), "expected latest chunk first, got: {}", hits[0].text);

        // best_last=true reverses ordering so highest-scoring hit lands last
        let reversed = store
            .search(
                "champion score report metric",
                SearchOptions {
                    top_k: 2,
                    recency_weight: Some(0.40),
                    best_last: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(reversed.len(), 2);
        assert!(reversed[1].text.contains("53.82"));

        // source_prefix scopes cleanly
        let scoped = store
            .search(
                "champion score report",
                SearchOptions {
                    top_k: 5,
                    source_prefix: Some("turn:01"),
                    recency_weight: Some(0.20),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(scoped.len(), 1);
        assert!(scoped[0].text.contains("47.21"));

        // Unified search with window > 0 expands contiguous chunks and merges overlapping spans
        let expanded = store
            .search(
                "champion score report",
                SearchOptions {
                    top_k: 4,
                    window: 2,
                    max_chars: Some(4000),
                    recency_weight: Some(0.40),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!expanded.is_empty());
        assert!(expanded[0].cid_lo < expanded[0].cid_hi, "window=2 should span multiple chunks");
        assert!(expanded[0].text.contains("53.82"));

        // Zero-hit search increments search_zero_hits
        let empty = store
            .search(
                "zzzznonexistentxyzzy99999",
                SearchOptions {
                    top_k: 5,
                    mode: "bm25",
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(empty.is_empty());

        let st = store.stats().unwrap();
        assert_eq!(st.dedup_skipped, 2);
        assert!(st.search_calls >= 5);
        assert!(st.search_zero_hits >= 1);
        assert!(st.avg_ingest_ms >= 0.0);
        assert!(st.avg_search_ms >= 0.0);
    }

    #[test]
    fn test_whitespace_pin_promotion_source_prefix_scale_and_defaults() {
        // 1. Default derives for downstream Rust callers
        let def_stats = StoreStats::default();
        assert_eq!(def_stats.chunks, 0);
        let def_note = Note::default();
        assert!(def_note.key.is_empty());

        // 2. Trailing whitespace hashes identically to trimmed text
        assert_eq!(
            text::normalize_content_hash("foo bar"),
            text::normalize_content_hash("  foo   bar \n\t ")
        );

        // 3. Re-ingesting duplicate with pinned=true promotes existing chunk so auto-FIFO cannot evict it
        let mut cfg = CogCacheConfig::default();
        cfg.dedup_chunks = true;
        cfg.max_mb = 2.0;
        cfg.high_watermark = 1.01;
        cfg.low_watermark = 0.50;
        let store = CogCacheStore::open_in_memory(cfg, Some(std::sync::Arc::new(DummyEmbedder))).unwrap();
        assert_eq!(
            store
                .ingest_chunks(
                    &[("critical pinned secret alpha_999".to_string(), 0)],
                    IngestOptions {
                        source: "turn:01",
                        pinned: false,
                        embed: true,
                        ..Default::default()
                    },
                )
                .unwrap(),
            1
        );
        // Re-ingest exact same chunk with trailing newline & pinned=true -> dedup skips insert AND promotes pinned=1
        assert_eq!(
            store
                .ingest_chunks(
                    &[("critical pinned secret alpha_999 \n".to_string(), 10)],
                    IngestOptions {
                        source: "turn:02",
                        pinned: true,
                        embed: true,
                        ..Default::default()
                    },
                )
                .unwrap(),
            0
        );

        // 4. Push 100 matching chunks under turn:99 (crowding out global top-60!) and verify
        //    source_prefix="turn:01" still retrieves turn:01 in bm25, dense, hybrid, AND multihop!
        store
            .ingest_chunks(
                &[("VAR target_alpha = link_beta_01 shared_query_needle".to_string(), 20)],
                IngestOptions {
                    source: "turn:01",
                    pinned: true,
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut crowd = Vec::new();
        for i in 0..100 {
            crowd.push((
                format!("shared_query_needle link_beta_01 crowd_entry_{i:04} extra_token_{i}"),
                (100 + i * 10) as i64,
            ));
        }
        store
            .ingest_chunks(
                &crowd,
                IngestOptions {
                    source: "turn:99",
                    pinned: false,
                    embed: true,
                    ..Default::default()
                },
            )
            .unwrap();

        for mode in ["bm25", "dense", "hybrid"] {
            let scoped = store
                .search(
                    "shared_query_needle",
                    SearchOptions {
                        top_k: 5,
                        source_prefix: Some("turn:01"),
                        mode,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(
                !scoped.is_empty(),
                "source_prefix='turn:01' returned 0 hits in mode={mode} when >60 later chunks matched"
            );
            assert!(
                scoped.iter().all(|h| h.source.starts_with("turn:01")),
                "source_prefix leaked in mode={mode}"
            );
        }

        // Multihop must also strictly obey source_prefix="turn:01" (never pull link_beta_01 from turn:99)
        let spans = store
            .search(
                "target_alpha shared_query_needle",
                SearchOptions {
                    top_k: 4,
                    source_prefix: Some("turn:01"),
                    window: 0,
                    max_chars: Some(4000),
                    multihop: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!spans.is_empty());
        assert!(
            spans.iter().all(|s| s.source.starts_with("turn:01")),
            "multihop leaked unrelated source: {:?}",
            spans
        );

        // Lower cap via set_max_mb and verify FIFO eviction preserves the promoted pinned chunk
        store.set_max_mb(0.08);
        let evicted = store.evict_if_needed(50).unwrap();
        assert!(evicted > 0, "expected FIFO eviction after lowering max_mb");
        let still_there = store
            .search(
                "critical pinned secret alpha_999",
                SearchOptions {
                    top_k: 3,
                    source_prefix: Some("turn:01"),
                    mode: "bm25",
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!still_there.is_empty(), "promoted pinned chunk was evicted!");
    }

    #[test]
    fn test_toolkit_schemas_guardrails_dedup_and_notes() {
        let store = std::sync::Arc::new(
            CogCacheStore::open_in_memory(CogCacheConfig::default(), None).unwrap(),
        );
        let chunks = vec![
            ("turn 1: port initially set to 6401".to_string(), 0),
            ("turn 2: routine health check ok".to_string(), 10),
            ("turn 3: port changed to 8942 final release".to_string(), 20),
            ("turn 4: verified latency on port 8942".to_string(), 30),
        ];
        store
            .ingest_chunks(
                &chunks,
                IngestOptions {
                    source: "chat",
                    embed: false,
                    ..Default::default()
                },
            )
            .unwrap();
        store
            .build_outline_note("outline", "Session Outline", 10)
            .unwrap();

        // 1. Read-only toolkit with default `"memory_"` prefix (2 tools)
        let tk_ro = CogCacheToolKit::new(
            std::sync::Arc::clone(&store),
            ToolKitConfig {
                include_notes: false,
                auto_expand_top: 1,
                search_mode: "bm25".into(),
                ..Default::default()
            },
        );
        assert_eq!(tk_ro.tool_names(), vec!["memory_search", "memory_expand"]);
        assert!(tk_ro.handles_tool("memory_search"));
        assert!(tk_ro.handles_tool("memory_expand"));
        assert!(!tk_ro.handles_tool("search"));
        assert!(!tk_ro.handles_tool("memory_save_note"));

        let openai = tk_ro.schemas("openai").unwrap();
        assert_eq!(openai.as_array().unwrap().len(), 2);
        assert_eq!(openai[0]["type"], "function");
        assert_eq!(openai[0]["function"]["name"], "memory_search");
        assert_eq!(openai[1]["function"]["name"], "memory_expand");

        let anthropic = tk_ro.schemas("anthropic").unwrap();
        assert_eq!(anthropic[0]["name"], "memory_search");
        assert!(anthropic[0].get("input_schema").is_some());

        let mcp = tk_ro.schemas("mcp").unwrap();
        assert_eq!(mcp[1]["name"], "memory_expand");
        assert!(mcp[1].get("inputSchema").is_some());

        // Calling a disabled note tool or unprefixed name returns a self-correcting error string
        let denied = tk_ro
            .call("memory_save_note", r#"{"key":"k","title":"t","body":"b"}"#)
            .unwrap();
        assert!(denied.contains("unknown tool"));
        let unprefixed = tk_ro.call("search", r#"{"query":"port 8942"}"#).unwrap();
        assert!(unprefixed.contains("unknown tool") && unprefixed.contains("memory_search"));

        // First search returns fresh hits + auto-expands top unseen hit
        let r1 = tk_ro
            .call("memory_search", r#"{"query":"port 8942","top_k":3}"#)
            .unwrap();
        assert!(r1.contains("8942"), "r1={r1}");
        assert!(r1.contains("memory_search('port 8942'):"), "r1={r1}");
        assert!(r1.contains("/4 | chat]"), "missing chronological cid/total framing: {r1}");
        assert!(r1.contains("[Expanded cid"), "missing auto-expand: {r1}");

        // Second identical search marks previously returned hits inline as "already shown"
        let r2 = tk_ro
            .call("memory_search", r#"{"query":"port 8942","top_k":3}"#)
            .unwrap();
        assert!(r2.contains("already shown"), "missing inline already-shown marker: {r2}");

        // next_turn clears seen_cids so hits appear fresh again
        assert_eq!(tk_ro.next_turn(), 2);
        let r3 = tk_ro
            .call("memory_search", r#"{"query":"port 8942","top_k":3}"#)
            .unwrap();
        assert!(!r3.contains("already shown"));

        // Out-of-range cid & malformed JSON produce self-correcting error strings (no panic / Err)
        let bad_cid = tk_ro.call("memory_expand", r#"{"cid":999}"#).unwrap();
        assert!(bad_cid.contains("out of valid range 1..4"));
        assert!(bad_cid.contains("memory_search()"));
        let bad_json = tk_ro.call("memory_search", "{not valid json").unwrap();
        assert!(bad_json.contains("invalid JSON"));

        // 2. Full toolkit with notes enabled (5 tools)
        let tk_notes = CogCacheToolKit::new(
            std::sync::Arc::clone(&store),
            ToolKitConfig {
                include_notes: true,
                search_mode: "bm25".into(),
                ..Default::default()
            },
        );
        assert_eq!(tk_notes.schemas("openai").unwrap().as_array().unwrap().len(), 5);
        assert!(tk_notes.handles_tool("memory_save_note"));
        assert!(tk_notes.handles_tool("memory_get_note"));
        assert!(tk_notes.handles_tool("memory_archive_note"));
        tk_notes.set_turn(7);

        let saved = tk_notes
            .call(
                "memory_save_note",
                r#"{"key":"deploy","title":"Deploy Port","body":"Final port is 8942","priority":"p0","constraints":["port=8942"]}"#,
            )
            .unwrap();
        assert!(saved.contains("Saved note `deploy`"));
        assert_eq!(store.get_note("deploy").unwrap().unwrap().updated_seq, 7);

        let got = tk_notes
            .call("memory_get_note", r#"{"key":"deploy"}"#)
            .unwrap();
        assert!(got.contains("Final port is 8942"));

        let missing = tk_notes
            .call("memory_get_note", r#"{"key":"nope"}"#)
            .unwrap();
        assert!(missing.contains("Active notes:") && missing.contains("deploy"));

        let prompt = tk_notes.system_prompt(true, true, None).unwrap();
        assert!(prompt.contains("1..4"));
        assert!(prompt.contains("`memory_search(query)`"));
        assert!(prompt.contains("`memory_save_note`"));
        assert!(prompt.contains("`deploy`"));
        assert!(prompt.contains("Session Outline"));

        let arch = tk_notes
            .call("memory_archive_note", r#"{"key":"deploy","status":"superseded"}"#)
            .unwrap();
        assert!(arch.contains("superseded"));
        assert_eq!(store.get_note("deploy").unwrap().unwrap().status, "superseded");

        let st = tk_notes.stats();
        assert_eq!(st.note_calls, 4);
        assert_eq!(st.total_calls, 4);

        // 3. Custom / empty tool_prefix and source_prefix isolation during auto_expand_top
        let tk_unprefixed = CogCacheToolKit::new(
            std::sync::Arc::clone(&store),
            ToolKitConfig {
                tool_prefix: "".into(),
                search_mode: "bm25".into(),
                ..Default::default()
            },
        );
        assert_eq!(tk_unprefixed.tool_names(), vec!["search", "expand"]);
        assert!(tk_unprefixed.handles_tool("search"));
        let r_unp = tk_unprefixed
            .call("search", r#"{"query":"port 8942","top_k":2}"#)
            .unwrap();
        assert!(r_unp.contains("search('port 8942'):"));

        // Verify both harness source_prefix and per-call source_prefix prevent auto_expand_top
        // and expand() from leaking neighboring chunks or out-of-scope cid bounds
        store
            .ingest(
                "secret-other-source-token-991",
                IngestOptions {
                    source: "private/secret",
                    embed: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let tk_scoped = CogCacheToolKit::new(
            std::sync::Arc::clone(&store),
            ToolKitConfig {
                auto_expand_top: 2,
                search_mode: "bm25".into(),
                source_prefix: Some("chat".into()),
                ..Default::default()
            },
        );
        let r_scoped = tk_scoped
            .call("memory_search", r#"{"query":"verified latency","top_k":2}"#)
            .unwrap();
        assert!(r_scoped.contains("8942"), "r_scoped={r_scoped}");
        assert!(
            !r_scoped.contains("secret-other-source-token-991"),
            "auto_expand_top leaked out-of-scope chunk: {r_scoped}"
        );
        assert!(
            r_scoped.contains("[Expanded cid 2..4 of 5]"),
            "expected scoped auto-expand cid bounds 2..4: {r_scoped}"
        );
        let exp_scoped = tk_scoped
            .call("memory_expand", r#"{"cid":4,"before":1,"after":2}"#)
            .unwrap();
        assert!(
            exp_scoped.contains("[Chunks cid 3..4 of 5]"),
            "expected scoped expand header 3..4 without leaking cid 5: {exp_scoped}"
        );
        assert!(!exp_scoped.contains("secret-other-source-token-991"));

        // Per-call source_prefix (with cfg.source_prefix = None) also scopes auto_expand_top
        let tk_call_scoped = CogCacheToolKit::new(
            std::sync::Arc::clone(&store),
            ToolKitConfig {
                auto_expand_top: 2,
                search_mode: "bm25".into(),
                source_prefix: None,
                ..Default::default()
            },
        );
        let r_call_scoped = tk_call_scoped
            .call(
                "memory_search",
                r#"{"query":"verified latency","top_k":2,"source_prefix":"chat"}"#,
            )
            .unwrap();
        assert!(
            !r_call_scoped.contains("secret-other-source-token-991"),
            "per-call source_prefix leaked out-of-scope chunk during auto_expand_top: {r_call_scoped}"
        );
        assert!(
            r_call_scoped.contains("[Expanded cid 2..4 of 5]"),
            "expected scoped per-call auto-expand cid bounds 2..4: {r_call_scoped}"
        );
    }
}
