use crate::embedder::Embedder;
use crate::error::{CogCacheError, Result};
use crate::text::{
    extract_content_words, extract_var_links, fine_chunk_text, i8_slice_as_u8, is_log_boilerplate,
    is_stopword, normalize_content_hash, quantize_int8, query_fusion_weights, safe_fts_or_query,
};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::{params, Connection, DatabaseName};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

static REGISTER_SQLITE_VEC: Once = Once::new();

static SESSION_HDR_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\[([^|\]]+\|[^\]]+)\]").unwrap());
static HEADING_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)^(?:#{1,4}\s+.+|(?:Chapter|Section|Part|Article|Appendix|FILE|===)\b.{0,80}|(?:class|def|async def|function|interface|struct|fn|impl|export)\s+[A-Za-z0-9_]+.*)").unwrap()
});

fn ensure_sqlite_vec_registered() {
    REGISTER_SQLITE_VEC.call_once(|| unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CogCacheConfig {
    /// Soft FIFO memory/disk cap in MiB (`<= 0.0` disables eviction).
    pub max_mb: f64,
    /// Recency boost factor in RRF scoring (`0.0` for static docs/code; `0.15-0.25` for live agents).
    pub recency_weight: f64,
    pub chunk_chars: usize,
    pub chunk_overlap_chars: usize,
    pub dedup_chunks: bool,
    pub enable_bg_eviction: bool,
    pub high_watermark: f64,
    pub low_watermark: f64,
    pub wal_checkpoint_every: usize,
    pub dense_dim: usize,
    pub bg_evict_interval_ms: u64,
    pub zlib_level: u32,
    pub salience_gate_logs: bool,
    pub min_rel_score: f64,
    pub multihop_depth: usize,
}

impl Default for CogCacheConfig {
    fn default() -> Self {
        Self {
            max_mb: 64.0,
            recency_weight: 0.0,
            chunk_chars: 380,
            chunk_overlap_chars: 40,
            dedup_chunks: true,
            enable_bg_eviction: false,
            high_watermark: 1.10,
            low_watermark: 0.95,
            wal_checkpoint_every: 64,
            dense_dim: 768,
            bg_evict_interval_ms: 2_000,
            zlib_level: 6,
            salience_gate_logs: true,
            min_rel_score: 0.70,
            multihop_depth: 4,
        }
    }
}

/// Options for [`CogCacheStore::ingest`] and [`CogCacheStore::ingest_chunks`].
#[derive(Debug, Clone)]
pub struct IngestOptions<'a> {
    pub source: &'a str,
    pub header: &'a str,
    pub pinned: bool,
    pub embed: bool,
    pub thread_id: &'a str,
}

impl Default for IngestOptions<'_> {
    fn default() -> Self {
        Self {
            source: "stream",
            header: "",
            pinned: false,
            embed: true,
            thread_id: "",
        }
    }
}

/// Options for unified [`CogCacheStore::search`] (covers both active pointer search and passive expanded retrieval).
#[derive(Debug, Clone)]
pub struct SearchOptions<'a> {
    pub top_k: usize,
    pub source_prefix: Option<&'a str>,
    /// `0` = single-chunk hits; `> 0` = expand ±`window` neighboring chunks and merge overlapping spans.
    pub window: usize,
    pub max_chars: Option<usize>,
    pub recency_weight: Option<f64>,
    pub mode: &'a str,
    /// When `true`, return hits in ascending score order (best match last for prompt attention).
    pub best_last: bool,
    /// When `true`, follow linked identifiers across a second BM25 hop.
    pub multihop: bool,
    pub snippet_chars: usize,
}

impl Default for SearchOptions<'_> {
    fn default() -> Self {
        Self {
            top_k: 6,
            source_prefix: None,
            window: 0,
            max_chars: None,
            recency_weight: None,
            mode: "hybrid",
            best_last: false,
            multihop: false,
            snippet_chars: 280,
        }
    }
}

/// Options for [`CogCacheStore::set_note`].
#[derive(Debug, Clone)]
pub struct NoteOptions<'a> {
    pub constraints: &'a [String],
    pub priority: &'a str,
    pub status: &'a str,
    pub updated_seq: i64,
}

impl Default for NoteOptions<'_> {
    fn default() -> Self {
        Self {
            constraints: &[],
            priority: "p1",
            status: "active",
            updated_seq: 0,
        }
    }
}

/// Canonical mutable working-state note (exempt from FIFO eviction).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Note {
    pub key: String,
    pub title: String,
    pub status: String,
    pub priority: String,
    pub constraints: Vec<String>,
    pub body: String,
    pub updated_seq: i64,
}

/// Unified search hit (single chunk when `window == 0`, or merged contiguous span when `window > 0`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchHit {
    pub cid: i64,
    pub cid_lo: i64,
    pub cid_hi: i64,
    pub source: String,
    pub seq_pos: i64,
    pub score: f64,
    pub snippet: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChunkEntry {
    pub cid: i64,
    pub source: String,
    pub seq_pos: i64,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExpandSpan {
    pub cid: i64,
    pub cid_lo: i64,
    pub cid_hi: i64,
    pub chunks: Vec<ChunkEntry>,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoreStats {
    pub is_memory: bool,
    pub notes: usize,
    pub chunks: usize,
    pub vectors: usize,
    pub next_cid: i64,
    pub used_bytes: u64,
    pub disk_bytes: u64,
    pub evicted_rows: usize,
    pub evict_runs: usize,
    pub last_vec_query_ms: f64,
    pub dedup_skipped: usize,
    pub search_calls: usize,
    pub search_zero_hits: usize,
    /// Mean wall-clock milliseconds spent in `score_candidates()` (BM25 + dense RRF + recency/source_prefix filtering; excludes zlib decompression & span assembly).
    pub avg_search_ms: f64,
    pub avg_ingest_ms: f64,
}

/// Compute an exclusive UTF-8 upper bound string for SQLite B-tree prefix range scans
/// (`ref >= prefix AND ref < upper`), avoiding `LIKE` wildcard escaping issues.
fn prefix_upper_bound(prefix: &str) -> Option<String> {
    let mut chars: Vec<char> = prefix.chars().collect();
    while let Some(c) = chars.pop() {
        if let Some(next_c) = char::from_u32((c as u32).saturating_add(1)) {
            chars.push(next_c);
            return Some(chars.into_iter().collect());
        }
    }
    None
}

fn zlib_compress(text: &str, level: u32) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(level.min(9)));
    enc.write_all(text.as_bytes())?;
    Ok(enc.finish()?)
}

fn zlib_decompress(blob: &[u8]) -> Result<String> {
    let mut dec = ZlibDecoder::new(blob);
    let mut s = String::new();
    dec.read_to_string(&mut s)?;
    Ok(s)
}

struct InnerState {
    conn: Connection,
    db_path: Option<PathBuf>,
    is_memory: bool,
    cfg: CogCacheConfig,
    next_cid: i64,
    total_chunks: usize,
    total_vecs: usize,
    df: HashMap<String, usize>,
    evicted_rows: usize,
    evict_runs: usize,
    last_vec_query_ms: f64,
    dedup_skipped: usize,
    ingest_calls: usize,
    total_ingest_ms: f64,
    search_calls: usize,
    search_zero_hits: usize,
    total_search_ms: f64,
}

impl InnerState {
    fn init_pragmas_and_schema(conn: &Connection, is_memory: bool, dense_dim: usize) -> Result<()> {
        conn.execute_batch("PRAGMA auto_vacuum = INCREMENTAL; PRAGMA temp_store = MEMORY; PRAGMA cache_size = -16384;")?;
        if !is_memory {
            conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
        }
        let schema = format!(
            r#"
            CREATE TABLE IF NOT EXISTS l2_threads (
                slug TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                priority TEXT NOT NULL DEFAULT 'p1',
                constraints_json TEXT NOT NULL DEFAULT '[]',
                body_z BLOB NOT NULL,
                updated_seq INTEGER NOT NULL DEFAULT 0
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS l2_fts USING fts5(
                slug UNINDEXED,
                title,
                constraints,
                body,
                content='',
                contentless_delete=1,
                tokenize="unicode61 tokenchars '_-'"
            );
            CREATE TABLE IF NOT EXISTS l3_chunks (
                cid INTEGER PRIMARY KEY,
                ref TEXT NOT NULL,
                thread_id TEXT NOT NULL DEFAULT '',
                seq_pos INTEGER NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                text_z BLOB NOT NULL,
                content_hash TEXT NOT NULL DEFAULT '',
                last_seen_seq INTEGER NOT NULL DEFAULT 0
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS l3_fts USING fts5(
                ref,
                text,
                content='',
                contentless_delete=1,
                tokenize="unicode61 tokenchars '_-'"
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS l3_vec USING vec0(
                embedding int8[{dense_dim}] distance_metric=cosine
            );
            CREATE INDEX IF NOT EXISTS idx_l3_pinned_cid ON l3_chunks(pinned, cid);
            "#
        );
        conn.execute_batch(&schema)?;
        Self::migrate_v03_schema(conn)?;
        Ok(())
    }

    /// Idempotently add v0.3 columns and indexes (`content_hash`, `last_seen_seq`,
    /// `idx_l3_content_hash`, `idx_l3_ref`) on both fresh opens and restored pre-v0.3 snapshots.
    fn migrate_v03_schema(conn: &Connection) -> Result<()> {
        let existing_cols: HashSet<String> = {
            let mut stmt = conn.prepare("PRAGMA table_info(l3_chunks)")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
            rows.filter_map(|r| r.ok()).collect()
        };
        if !existing_cols.contains("content_hash") {
            conn.execute_batch("ALTER TABLE l3_chunks ADD COLUMN content_hash TEXT NOT NULL DEFAULT '';")?;
        }
        if !existing_cols.contains("last_seen_seq") {
            conn.execute_batch("ALTER TABLE l3_chunks ADD COLUMN last_seen_seq INTEGER NOT NULL DEFAULT 0;")?;
        }
        conn.execute_batch(
            r#"
            CREATE INDEX IF NOT EXISTS idx_l3_content_hash ON l3_chunks(content_hash) WHERE content_hash != '';
            CREATE INDEX IF NOT EXISTS idx_l3_ref ON l3_chunks(ref);
            "#,
        )?;
        Ok(())
    }

    fn used_bytes(&self) -> Result<u64> {
        let pc: i64 = self.conn.query_row("PRAGMA page_count;", [], |r| r.get(0))?;
        let fc: i64 = self.conn.query_row("PRAGMA freelist_count;", [], |r| r.get(0))?;
        let ps: i64 = self.conn.query_row("PRAGMA page_size;", [], |r| r.get(0))?;
        Ok(((pc - fc).max(0) as u64) * (ps.max(0) as u64))
    }

    fn disk_bytes(&self) -> Result<u64> {
        if self.is_memory {
            return self.used_bytes();
        }
        let Some(ref path) = self.db_path else {
            return self.used_bytes();
        };
        let mut total = 0u64;
        let base = path.to_string_lossy();
        for suffix in ["", "-wal", "-shm"] {
            let p = PathBuf::from(format!("{}{}", base, suffix));
            if let Ok(meta) = std::fs::metadata(&p) {
                total += meta.len();
            }
        }
        Ok(total)
    }

    fn refresh_counters_from_db(&mut self) -> Result<()> {
        let max_cid: i64 = self
            .conn
            .query_row("SELECT COALESCE(MAX(cid), 0) FROM l3_chunks", [], |r| r.get(0))?;
        let cnt: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM l3_chunks", [], |r| r.get(0))?;
        let vcnt: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM l3_vec", [], |r| r.get(0))
            .unwrap_or(0);
        self.next_cid = max_cid + 1;
        self.total_chunks = cnt.max(0) as usize;
        self.total_vecs = vcnt.max(0) as usize;
        Ok(())
    }

    fn evict_fifo_if_needed(&mut self, batch_rows: usize) -> Result<usize> {
        let base_cap = (self.cfg.max_mb * 1024.0 * 1024.0) as u64;
        if base_cap == 0 {
            return Ok(0);
        }
        let high_bytes = ((base_cap as f64) * self.cfg.high_watermark) as u64;
        let low_bytes = ((base_cap as f64) * self.cfg.low_watermark) as u64;
        if self.used_bytes()? <= high_bytes {
            return Ok(0);
        }

        let mut evicted_total = 0usize;
        for _ in 0..32 {
            if self.used_bytes()? <= low_bytes {
                break;
            }
            let cids: Vec<i64> = {
                let mut stmt = self
                    .conn
                    .prepare("SELECT cid FROM l3_chunks WHERE pinned = 0 ORDER BY cid ASC LIMIT ?1")?;
                let rows = stmt.query_map(params![batch_rows as i64], |r| r.get::<_, i64>(0))?;
                let mut v = Vec::new();
                for r in rows {
                    v.push(r?);
                }
                v
            };
            if cids.is_empty() {
                break;
            }
            let lo_cid = cids[0];
            let hi_cid = *cids.last().unwrap();
            let tx = self.conn.transaction()?;
            tx.execute(
                "DELETE FROM l3_fts WHERE rowid IN (SELECT cid FROM l3_chunks WHERE pinned = 0 AND cid BETWEEN ?1 AND ?2)",
                params![lo_cid, hi_cid],
            )?;
            tx.execute(
                "DELETE FROM l3_vec WHERE rowid IN (SELECT cid FROM l3_chunks WHERE pinned = 0 AND cid BETWEEN ?1 AND ?2)",
                params![lo_cid, hi_cid],
            )?;
            tx.execute(
                "DELETE FROM l3_chunks WHERE pinned = 0 AND cid BETWEEN ?1 AND ?2",
                params![lo_cid, hi_cid],
            )?;
            tx.commit()?;
            evicted_total += cids.len();
            self.evicted_rows += cids.len();
            self.evict_runs += 1;
        }

        if evicted_total > 0 {
            self.conn.execute("INSERT INTO l3_fts(l3_fts) VALUES('optimize');", [])?;
            self.conn.execute("VACUUM;", [])?;
            if !self.is_memory {
                let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            }
            self.refresh_counters_from_db()?;
        }
        Ok(evicted_total)
    }

    fn fetch_texts(&self, cids: &[i64]) -> Result<HashMap<i64, (String, i64, String)>> {
        if cids.is_empty() {
            return Ok(HashMap::new());
        }
        let placeholders = vec!["?"; cids.len()].join(",");
        let sql = format!(
            "SELECT cid, seq_pos, ref, text_z FROM l3_chunks WHERE cid IN ({})",
            placeholders
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(cids.iter()), |r| {
            let cid: i64 = r.get(0)?;
            let seq_pos: i64 = r.get(1)?;
            let rref: String = r.get(2)?;
            let blob: Vec<u8> = r.get(3)?;
            Ok((cid, seq_pos, rref, blob))
        })?;
        let mut out = HashMap::with_capacity(cids.len());
        for row in rows {
            let (cid, seq_pos, rref, blob) = row?;
            let txt = zlib_decompress(&blob)?;
            out.insert(cid, (txt, seq_pos, rref));
        }
        Ok(out)
    }

    fn bm25_cids(&self, terms: &[String], limit: usize, ref_prefix: Option<&str>) -> Vec<i64> {
        let q = safe_fts_or_query(terms, Some(&self.df), 20);
        if q.is_empty() {
            return Vec::new();
        }
        let pfx_clean = ref_prefix.map(|s| s.trim()).filter(|s| !s.is_empty());
        if let Some(pfx) = pfx_clean {
            if let Some(upper) = prefix_upper_bound(pfx) {
                let Ok(mut stmt) = self.conn.prepare(
                    "SELECT l3_fts.rowid FROM l3_fts JOIN l3_chunks c ON c.cid = l3_fts.rowid WHERE l3_fts MATCH ?1 AND c.ref >= ?2 AND c.ref < ?3 ORDER BY bm25(l3_fts) ASC LIMIT ?4",
                ) else {
                    return Vec::new();
                };
                let Ok(rows) = stmt.query_map(params![q, pfx, upper, limit as i64], |r| r.get::<_, i64>(0)) else {
                    return Vec::new();
                };
                return rows.filter_map(|r| r.ok()).collect();
            }
            let Ok(mut stmt) = self.conn.prepare(
                "SELECT l3_fts.rowid FROM l3_fts JOIN l3_chunks c ON c.cid = l3_fts.rowid WHERE l3_fts MATCH ?1 AND substr(c.ref, 1, ?2) = ?3 ORDER BY bm25(l3_fts) ASC LIMIT ?4",
            ) else {
                return Vec::new();
            };
            let Ok(rows) = stmt.query_map(params![q, pfx.chars().count() as i64, pfx, limit as i64], |r| r.get::<_, i64>(0)) else {
                return Vec::new();
            };
            return rows.filter_map(|r| r.ok()).collect();
        }
        let Ok(mut stmt) = self
            .conn
            .prepare("SELECT rowid FROM l3_fts WHERE l3_fts MATCH ?1 ORDER BY bm25(l3_fts) ASC LIMIT ?2")
        else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![q, limit as i64], |r| r.get::<_, i64>(0)) else {
            return Vec::new();
        };
        rows.filter_map(|r| r.ok()).collect()
    }
}

/// Thread-safe CogCache v2 L1-L3 virtual memory store backed by bundled SQLite + FTS5 + sqlite-vec.
pub struct CogCacheStore {
    inner: Arc<Mutex<InnerState>>,
    embedder: Option<Arc<dyn Embedder>>,
    stop_flag: Arc<AtomicBool>,
    bg_thread: Option<JoinHandle<()>>,
}

impl CogCacheStore {
    /// Open an ephemeral `:memory:` store (default) or an on-disk SQLite file.
    pub fn open(
        db_path: Option<&Path>,
        cfg: CogCacheConfig,
        embedder: Option<Arc<dyn Embedder>>,
    ) -> Result<Self> {
        ensure_sqlite_vec_registered();
        let (conn, is_memory, owned_path) = match db_path {
            None => (Connection::open_in_memory()?, true, None),
            Some(p) if p.to_string_lossy() == ":memory:" => (Connection::open_in_memory()?, true, None),
            Some(p) => {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                (Connection::open(p)?, false, Some(p.to_path_buf()))
            }
        };
        InnerState::init_pragmas_and_schema(&conn, is_memory, cfg.dense_dim)?;

        let mut state = InnerState {
            conn,
            db_path: owned_path,
            is_memory,
            cfg: cfg.clone(),
            next_cid: 1,
            total_chunks: 0,
            total_vecs: 0,
            df: HashMap::new(),
            evicted_rows: 0,
            evict_runs: 0,
            last_vec_query_ms: 0.0,
            dedup_skipped: 0,
            ingest_calls: 0,
            total_ingest_ms: 0.0,
            search_calls: 0,
            search_zero_hits: 0,
            total_search_ms: 0.0,
        };
        state.refresh_counters_from_db()?;
        let inner = Arc::new(Mutex::new(state));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let bg_thread = if cfg.enable_bg_eviction {
            let inner_c = Arc::clone(&inner);
            let stop_c = Arc::clone(&stop_flag);
            let interval = Duration::from_millis(cfg.bg_evict_interval_ms.max(200));
            Some(thread::spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    thread::sleep(interval);
                    if stop_c.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok(mut guard) = inner_c.lock() {
                        let _ = guard.evict_fifo_if_needed(4_000);
                    }
                }
            }))
        } else {
            None
        };

        Ok(Self {
            inner,
            embedder,
            stop_flag,
            bg_thread,
        })
    }

    /// Open a store backed by the process-wide shared CPU ONNX embedder (`0 MB` GPU VRAM).
    #[cfg(feature = "onnx")]
    pub fn open_default(db_path: Option<&Path>, cfg: CogCacheConfig) -> Result<Self> {
        let emb = crate::embedder::onnx_embedder::OnnxEmbeddingGemma2::shared_default()?;
        Self::open(db_path, cfg, Some(emb))
    }

    pub fn open_in_memory(cfg: CogCacheConfig, embedder: Option<Arc<dyn Embedder>>) -> Result<Self> {
        Self::open(None, cfg, embedder)
    }

    /// Restore an ephemeral `:memory:` CogCacheStore from a previously serialized snapshot blob.
    pub fn from_snapshot(
        snapshot: &[u8],
        cfg: CogCacheConfig,
        embedder: Option<Arc<dyn Embedder>>,
    ) -> Result<Self> {
        ensure_sqlite_vec_registered();
        let conn = Connection::open_in_memory()?;
        unsafe {
            let n = snapshot.len();
            let buf = rusqlite::ffi::sqlite3_malloc64(n as u64) as *mut u8;
            if buf.is_null() {
                return Err(CogCacheError::InvalidArg("sqlite3_malloc64 failed".into()));
            }
            std::ptr::copy_nonoverlapping(snapshot.as_ptr(), buf, n);
            let flags = rusqlite::ffi::SQLITE_DESERIALIZE_FREEONCLOSE
                | rusqlite::ffi::SQLITE_DESERIALIZE_RESIZEABLE;
            let rc = rusqlite::ffi::sqlite3_deserialize(
                conn.handle(),
                c"main".as_ptr(),
                buf,
                n as i64,
                n as i64,
                flags,
            );
            if rc != rusqlite::ffi::SQLITE_OK {
                rusqlite::ffi::sqlite3_free(buf as *mut _);
                return Err(CogCacheError::InvalidArg(format!(
                    "sqlite3_deserialize failed with code {}",
                    rc
                )));
            }
        }
        // Re-ensure pragmas and v0.3 columns + indexes after deserialize
        let _ = conn.execute_batch("PRAGMA temp_store = MEMORY; PRAGMA cache_size = -16384;");
        InnerState::migrate_v03_schema(&conn)?;
        let mut state = InnerState {
            conn,
            db_path: None,
            is_memory: true,
            cfg,
            next_cid: 1,
            total_chunks: 0,
            total_vecs: 0,
            df: HashMap::new(),
            evicted_rows: 0,
            evict_runs: 0,
            last_vec_query_ms: 0.0,
            dedup_skipped: 0,
            ingest_calls: 0,
            total_ingest_ms: 0.0,
            search_calls: 0,
            search_zero_hits: 0,
            total_search_ms: 0.0,
        };
        state.refresh_counters_from_db()?;
        Ok(Self {
            inner: Arc::new(Mutex::new(state)),
            embedder,
            stop_flag: Arc::new(AtomicBool::new(false)),
            bg_thread: None,
        })
    }

    /// Serialize the entire `:memory:` or on-disk SQLite DB into a portable byte vector.
    pub fn snapshot(&self) -> Result<Vec<u8>> {
        let guard = self.inner.lock().unwrap();
        let data = guard.conn.serialize(DatabaseName::Main)?;
        Ok(data.as_ref().to_vec())
    }

    pub fn checkpoint_wal(&self) -> Result<()> {
        let guard = self.inner.lock().unwrap();
        if !guard.is_memory {
            guard.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        }
        Ok(())
    }

    pub fn used_bytes(&self) -> Result<u64> {
        self.inner.lock().unwrap().used_bytes()
    }

    pub fn disk_bytes(&self) -> Result<u64> {
        self.inner.lock().unwrap().disk_bytes()
    }

    pub fn set_max_mb(&self, max_mb: f64) {
        self.inner.lock().unwrap().cfg.max_mb = max_mb;
    }

    pub fn evict_if_needed(&self, batch_rows: usize) -> Result<usize> {
        self.inner.lock().unwrap().evict_fifo_if_needed(batch_rows)
    }

    pub fn stats(&self) -> Result<StoreStats> {
        let g = self.inner.lock().unwrap();
        let notes_cnt: i64 = g
            .conn
            .query_row("SELECT COUNT(*) FROM l2_threads", [], |r| r.get(0))?;
        let avg_search_ms = if g.search_calls > 0 {
            (g.total_search_ms / (g.search_calls as f64) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        let avg_ingest_ms = if g.ingest_calls > 0 {
            (g.total_ingest_ms / (g.ingest_calls as f64) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        Ok(StoreStats {
            is_memory: g.is_memory,
            notes: notes_cnt.max(0) as usize,
            chunks: g.total_chunks,
            vectors: g.total_vecs,
            next_cid: g.next_cid,
            used_bytes: g.used_bytes()?,
            disk_bytes: g.disk_bytes()?,
            evicted_rows: g.evicted_rows,
            evict_runs: g.evict_runs,
            last_vec_query_ms: g.last_vec_query_ms,
            dedup_skipped: g.dedup_skipped,
            search_calls: g.search_calls,
            search_zero_hits: g.search_zero_hits,
            avg_search_ms,
            avg_ingest_ms,
        })
    }

    // ---- Working Notes (Mutable, Keyed, Exempt from FIFO Eviction) ----
    pub fn set_note(&self, key: &str, title: &str, body: &str, opts: NoteOptions<'_>) -> Result<()> {
        let c_json = serde_json::to_string(opts.constraints)?;
        let c_str = opts.constraints.join(" ");
        let mut g = self.inner.lock().unwrap();
        let body_z = zlib_compress(body, g.cfg.zlib_level)?;
        let tx = g.conn.transaction()?;
        tx.execute(
            r#"
            INSERT INTO l2_threads(slug, title, status, priority, constraints_json, body_z, updated_seq)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(slug) DO UPDATE SET
                title=excluded.title,
                status=excluded.status,
                priority=excluded.priority,
                constraints_json=excluded.constraints_json,
                body_z=excluded.body_z,
                updated_seq=excluded.updated_seq
            "#,
            params![key, title, opts.status, opts.priority, c_json, body_z, opts.updated_seq],
        )?;
        let rowid: i64 = tx.query_row(
            "SELECT rowid FROM l2_threads WHERE slug = ?1",
            params![key],
            |r| r.get(0),
        )?;
        tx.execute("DELETE FROM l2_fts WHERE rowid = ?1", params![rowid])?;
        tx.execute(
            "INSERT INTO l2_fts(rowid, slug, title, constraints, body) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![rowid, key, title, c_str, body],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_note(&self, key: &str) -> Result<Option<Note>> {
        let g = self.inner.lock().unwrap();
        let mut stmt = g.conn.prepare(
            "SELECT slug, title, status, priority, constraints_json, body_z, updated_seq FROM l2_threads WHERE slug = ?1",
        )?;
        let mut rows = stmt.query_map(params![key], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Vec<u8>>(5)?,
                r.get::<_, i64>(6)?,
            ))
        })?;
        if let Some(row) = rows.next() {
            let (key, title, status, priority, c_json, body_z, updated_seq) = row?;
            return Ok(Some(Note {
                key,
                title,
                status,
                priority,
                constraints: serde_json::from_str(&c_json).unwrap_or_default(),
                body: zlib_decompress(&body_z)?,
                updated_seq,
            }));
        }
        Ok(None)
    }

    pub fn set_note_status(&self, key: &str, status: &str) -> Result<bool> {
        let g = self.inner.lock().unwrap();
        let changed = g.conn.execute(
            "UPDATE l2_threads SET status = ?1 WHERE slug = ?2",
            params![status, key],
        )?;
        Ok(changed > 0)
    }

    pub fn delete_note(&self, key: &str) -> Result<bool> {
        let mut g = self.inner.lock().unwrap();
        let tx = g.conn.transaction()?;
        let rowid_opt: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM l2_threads WHERE slug = ?1",
                params![key],
                |r| r.get(0),
            )
            .ok();
        let Some(rowid) = rowid_opt else {
            return Ok(false);
        };
        tx.execute("DELETE FROM l2_fts WHERE rowid = ?1", params![rowid])?;
        tx.execute("DELETE FROM l2_threads WHERE slug = ?1", params![key])?;
        tx.commit()?;
        Ok(true)
    }

    /// Render a compact Markdown summary of working notes suitable for prompt injection.
    /// `max_items = None` or `Some(0)` renders all matching notes; otherwise caps and appends an overflow hint.
    pub fn render_notes(&self, active_only: bool, max_items: Option<usize>) -> Result<String> {
        let g = self.inner.lock().unwrap();
        let sql = if active_only {
            "SELECT slug, title, status, priority, constraints_json FROM l2_threads WHERE lower(status) NOT IN ('archived', 'superseded') ORDER BY priority ASC, updated_seq DESC, slug ASC"
        } else {
            "SELECT slug, title, status, priority, constraints_json FROM l2_threads ORDER BY priority ASC, updated_seq DESC, slug ASC"
        };
        let mut stmt = g.conn.prepare(sql)?;
        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let total = rows.len();
        let cap = match max_items {
            Some(n) if n > 0 => n,
            _ => usize::MAX,
        };
        let mut lines = vec!["## Working Notes".to_string()];
        for (key, title, status, priority, c_json) in rows.into_iter().take(cap) {
            let cons: Vec<String> = serde_json::from_str(&c_json).unwrap_or_default();
            let c_str = if cons.is_empty() {
                String::new()
            } else {
                format!(" | constraints: {}", cons.join("; "))
            };
            lines.push(format!("- [{}|{}] `{}`: {}{}", priority, status, key, title, c_str));
        }
        if total == 0 {
            lines.push("(none)".to_string());
        } else if total > cap {
            let remaining = total - cap;
            let scope = if active_only { "active " } else { "" };
            lines.push(format!(
                "... (+{} more {}notes; use search_notes() to inspect)",
                remaining, scope
            ));
        }
        Ok(lines.join("\n"))
    }

    /// Search working notes via FTS5 BM25, or list all matching notes when `query` is empty.
    pub fn search_notes(
        &self,
        query: &str,
        active_only: bool,
        limit: Option<usize>,
    ) -> Result<Vec<Note>> {
        let lim = limit.map(|l| l as i64).unwrap_or(-1);
        let g = self.inner.lock().unwrap();

        if query.trim().is_empty() {
            let sql = if active_only {
                "SELECT slug, title, status, priority, constraints_json, body_z, updated_seq FROM l2_threads WHERE lower(status) NOT IN ('archived', 'superseded') ORDER BY priority ASC, updated_seq DESC, slug ASC LIMIT ?1"
            } else {
                "SELECT slug, title, status, priority, constraints_json, body_z, updated_seq FROM l2_threads ORDER BY priority ASC, updated_seq DESC, slug ASC LIMIT ?1"
            };
            let mut stmt = g.conn.prepare(sql)?;
            let rows = stmt.query_map(params![lim], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, Vec<u8>>(5)?,
                    r.get::<_, i64>(6)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows {
                let (key, title, status, priority, c_json, body_z, updated_seq) = row?;
                out.push(Note {
                    key,
                    title,
                    status,
                    priority,
                    constraints: serde_json::from_str(&c_json).unwrap_or_default(),
                    body: zlib_decompress(&body_z)?,
                    updated_seq,
                });
            }
            return Ok(out);
        }

        let q = safe_fts_or_query(&extract_content_words(query), None, 16);
        if q.is_empty() {
            return Ok(Vec::new());
        }
        let sql = if active_only {
            r#"
            SELECT t.slug, t.title, t.status, t.priority, t.constraints_json, t.body_z, t.updated_seq
            FROM l2_fts
            JOIN l2_threads t ON t.rowid = l2_fts.rowid
            WHERE l2_fts MATCH ?1 AND lower(t.status) NOT IN ('archived', 'superseded')
            ORDER BY bm25(l2_fts) ASC
            LIMIT ?2
            "#
        } else {
            r#"
            SELECT t.slug, t.title, t.status, t.priority, t.constraints_json, t.body_z, t.updated_seq
            FROM l2_fts
            JOIN l2_threads t ON t.rowid = l2_fts.rowid
            WHERE l2_fts MATCH ?1
            ORDER BY bm25(l2_fts) ASC
            LIMIT ?2
            "#
        };
        let mut stmt = g.conn.prepare(sql)?;
        let rows = stmt.query_map(params![q, lim], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Vec<u8>>(5)?,
                r.get::<_, i64>(6)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (key, title, status, priority, c_json, body_z, updated_seq) = row?;
            out.push(Note {
                key,
                title,
                status,
                priority,
                constraints: serde_json::from_str(&c_json).unwrap_or_default(),
                body: zlib_decompress(&body_z)?,
                updated_seq,
            });
        }
        Ok(out)
    }

    /// Zero-LLM-cost structural skeleton saved as a pinned working note (exempt from FIFO eviction).
    pub fn build_outline_note(&self, key: &str, title: &str, max_entries: usize) -> Result<String> {
        let rows: Vec<(i64, String, Vec<u8>)> = {
            let g = self.inner.lock().unwrap();
            let mut stmt = g.conn.prepare("SELECT cid, ref, text_z FROM l3_chunks ORDER BY cid ASC")?;
            let mapped = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            let mut v = Vec::new();
            for r in mapped {
                v.push(r?);
            }
            v
        };
        if rows.is_empty() {
            return Ok(String::new());
        }
        let total = rows.len();
        let last_cid = rows.last().unwrap().0;
        let first_txt = zlib_decompress(&rows[0].2)?;
        let mut entries = Vec::new();

        if SESSION_HDR_RE.is_match(&first_txt) {
            let mut sessions: Vec<(i64, i64, String, String)> = Vec::new();
            let mut cur_hdr: Option<String> = None;
            let mut lo_c = 0i64;
            let mut hi_c = 0i64;
            let mut preview = String::new();
            for (c, rref, blob) in &rows {
                let txt = zlib_decompress(blob)?;
                let (hdr, body) = if let Some(cap) = SESSION_HDR_RE.captures(&txt) {
                    let h = cap[1].trim().to_string();
                    let m = cap.get(0).unwrap();
                    (h, txt[m.end()..].trim().to_string())
                } else {
                    (rref.clone(), txt.trim().to_string())
                };
                if cur_hdr.as_deref() != Some(hdr.as_str()) {
                    if let Some(prev_h) = cur_hdr.take() {
                        sessions.push((lo_c, hi_c, prev_h, preview));
                    }
                    cur_hdr = Some(hdr);
                    lo_c = *c;
                    hi_c = *c;
                    preview = body.replace('\n', " ").chars().take(95).collect();
                } else {
                    hi_c = *c;
                }
            }
            if let Some(prev_h) = cur_hdr {
                sessions.push((lo_c, hi_c, prev_h, preview));
            }
            let step = ((sessions.len() + max_entries - 1) / max_entries.max(1)).max(1);
            for (lo, hi, hdr, prev) in sessions.into_iter().step_by(step).take(max_entries) {
                entries.push(format!("- [cid {}..{} | {}] {}...", lo, hi, hdr, prev));
            }
        } else {
            let mut landmarks: Vec<(i64, String)> = Vec::new();
            for (c, _, blob) in &rows {
                let txt = zlib_decompress(blob)?;
                for line in txt.lines().take(3) {
                    let s = line.trim();
                    if HEADING_RE.is_match(s) {
                        landmarks.push((*c, s.chars().take(95).collect()));
                        break;
                    }
                }
            }
            if landmarks.len() >= 6 {
                let step = ((landmarks.len() + max_entries - 1) / max_entries.max(1)).max(1);
                for (c, s) in landmarks.into_iter().step_by(step).take(max_entries) {
                    entries.push(format!("- [cid={}] {}", c, s));
                }
            } else {
                let n_pts = max_entries.min(total);
                let mut seen_idx = HashSet::new();
                for i in 0..n_pts {
                    let idx = if n_pts <= 1 {
                        0
                    } else {
                        ((i as f64) * ((total - 1) as f64) / ((n_pts - 1) as f64)).round() as usize
                    };
                    if seen_idx.insert(idx) {
                        let (c, _, blob) = &rows[idx];
                        let txt: String = zlib_decompress(blob)?
                            .replace('\n', " ")
                            .trim()
                            .chars()
                            .take(90)
                            .collect();
                        entries.push(format!("- [cid={}] {}...", c, txt));
                    }
                }
            }
        }

        let outline = format!(
            "## {} (total chunks: {}, cids 1..{})\n{}",
            title,
            total,
            last_cid,
            entries.join("\n")
        );
        self.set_note(
            key,
            title,
            &outline,
            NoteOptions {
                status: "pinned",
                priority: "p0",
                ..Default::default()
            },
        )?;
        Ok(outline)
    }

    // ---- Paged Archive (Compressed + FTS5 + sqlite-vec int8[768]) ----
    pub fn ingest_chunks(
        &self,
        chunks: &[(String, i64)],
        opts: IngestOptions<'_>,
    ) -> Result<usize> {
        let rref = opts.source;
        let thread_id = opts.thread_id;
        let pinned = opts.pinned;
        let embed_dense = opts.embed;
        if chunks.is_empty() {
            return Ok(0);
        }
        let t0 = Instant::now();

        let (salience_gate, dense_dim, zlevel, dedup_enabled, wal_every) = {
            let g = self.inner.lock().unwrap();
            (
                g.cfg.salience_gate_logs,
                g.cfg.dense_dim,
                g.cfg.zlib_level,
                g.cfg.dedup_chunks,
                g.cfg.wal_checkpoint_every,
            )
        };

        // Step 1: Content-hash deduplication BEFORE ONNX embedding (skips redundant CPU work + storage).
        let mut filtered: Vec<(&str, i64, String)> = Vec::with_capacity(chunks.len());
        let mut dup_existing_cids: Vec<i64> = Vec::new();
        let mut skipped_count = 0usize;

        if dedup_enabled {
            let mut batch_hashes: HashSet<String> = HashSet::with_capacity(chunks.len());
            let mut candidate_hashes: Vec<(usize, String)> = Vec::with_capacity(chunks.len());
            for (i, (txt, _)) in chunks.iter().enumerate() {
                let h = normalize_content_hash(txt);
                if !batch_hashes.insert(h.clone()) {
                    skipped_count += 1;
                    continue;
                }
                candidate_hashes.push((i, h));
            }
            let existing_map: HashMap<String, i64> = {
                let g = self.inner.lock().unwrap();
                let mut found = HashMap::new();
                for chunk_slice in candidate_hashes.chunks(400) {
                    let placeholders = vec!["?"; chunk_slice.len()].join(",");
                    let sql = format!(
                        "SELECT content_hash, cid FROM l3_chunks WHERE content_hash IN ({})",
                        placeholders
                    );
                    if let Ok(mut stmt) = g.conn.prepare(&sql) {
                        let params_iter = chunk_slice.iter().map(|(_, h)| h.as_str());
                        if let Ok(rows) = stmt.query_map(rusqlite::params_from_iter(params_iter), |r| {
                            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
                        }) {
                            for row in rows.flatten() {
                                found.insert(row.0, row.1);
                            }
                        }
                    }
                }
                found
            };
            for (orig_i, h) in candidate_hashes {
                if let Some(&cid) = existing_map.get(&h) {
                    dup_existing_cids.push(cid);
                    skipped_count += 1;
                } else {
                    let (ref txt, pos) = chunks[orig_i];
                    filtered.push((txt.as_str(), pos, h));
                }
            }
        } else {
            for (txt, pos) in chunks {
                filtered.push((txt.as_str(), *pos, normalize_content_hash(txt)));
            }
        }

        let pin_i = if pinned { 1i64 } else { 0i64 };
        if filtered.is_empty() {
            let mut g = self.inner.lock().unwrap();
            let touch_seq = (g.next_cid - 1).max(1);
            if !dup_existing_cids.is_empty() {
                let tx = g.conn.transaction()?;
                {
                    let mut st_u = tx.prepare_cached(
                        "UPDATE l3_chunks SET last_seen_seq = ?1, pinned = MAX(pinned, ?2) WHERE cid = ?3",
                    )?;
                    for cid in &dup_existing_cids {
                        st_u.execute(params![touch_seq, pin_i, *cid])?;
                    }
                }
                tx.commit()?;
            }
            g.dedup_skipped += skipped_count;
            g.ingest_calls += 1;
            g.total_ingest_ms += t0.elapsed().as_secs_f64() * 1000.0;
            return Ok(0);
        }

        // Step 2: Run CPU ONNX embedding outside SQLite lock so queries aren't blocked.
        let mut dense_map: HashMap<usize, Vec<i8>> = HashMap::new();
        if embed_dense {
            if let Some(ref emb) = self.embedder {
                let mut dense_indices = Vec::new();
                let mut dense_texts: Vec<&str> = Vec::new();
                for (i, (txt, _, _)) in filtered.iter().enumerate() {
                    if salience_gate && is_log_boilerplate(txt) {
                        continue;
                    }
                    dense_indices.push(i);
                    dense_texts.push(*txt);
                }
                if !dense_texts.is_empty() {
                    let raw_vecs = emb.encode(&dense_texts, false)?;
                    for (orig_i, vec) in dense_indices.into_iter().zip(raw_vecs.into_iter()) {
                        dense_map.insert(orig_i, quantize_int8(&vec, dense_dim));
                    }
                }
            }
        }

        let mut g = self.inner.lock().unwrap();
        let start_cid = g.next_cid;
        let mut new_vecs = 0usize;

        // Pre-compress & update df before transaction
        let mut compressed: Vec<Vec<u8>> = Vec::with_capacity(filtered.len());
        for (txt, _, _) in &filtered {
            compressed.push(zlib_compress(txt, zlevel)?);
            let combined = format!("{} {}", rref, txt);
            for w in extract_content_words(&combined) {
                *g.df.entry(w).or_insert(0) += 1;
            }
        }

        let new_last_seq = start_cid + (filtered.len() as i64) - 1;
        {
            let tx = g.conn.transaction()?;
            {
                let mut st_c = tx.prepare_cached(
                    "INSERT INTO l3_chunks(cid, ref, thread_id, seq_pos, pinned, text_z, content_hash, last_seen_seq) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                )?;
                let mut st_f = tx.prepare_cached(
                    "INSERT INTO l3_fts(rowid, ref, text) VALUES (?1, ?2, ?3)",
                )?;
                let mut st_v = tx.prepare_cached(
                    "INSERT INTO l3_vec(rowid, embedding) VALUES (?1, vec_int8(?2))",
                )?;
                let pin_i = if pinned { 1i64 } else { 0i64 };
                for (i, ((txt, pos, chash), blob)) in filtered.iter().zip(compressed.iter()).enumerate() {
                    let cid = start_cid + (i as i64);
                    st_c.execute(params![cid, rref, thread_id, *pos, pin_i, blob, chash, cid])?;
                    st_f.execute(params![cid, rref, txt])?;
                    if let Some(qvec) = dense_map.get(&i) {
                        st_v.execute(params![cid, i8_slice_as_u8(qvec)])?;
                        new_vecs += 1;
                    }
                }
                if !dup_existing_cids.is_empty() {
                    let mut st_u = tx.prepare_cached(
                        "UPDATE l3_chunks SET last_seen_seq = ?1, pinned = MAX(pinned, ?2) WHERE cid = ?3",
                    )?;
                    for cid in &dup_existing_cids {
                        st_u.execute(params![new_last_seq, pin_i, *cid])?;
                    }
                }
            }
            tx.commit()?;
        }

        g.next_cid = start_cid + (filtered.len() as i64);
        g.total_chunks += filtered.len();
        g.total_vecs += new_vecs;
        g.dedup_skipped += skipped_count;
        g.ingest_calls += 1;
        g.total_ingest_ms += t0.elapsed().as_secs_f64() * 1000.0;
        if !g.is_memory && wal_every > 0 && (g.ingest_calls % wal_every == 0) {
            let _ = g.conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        }
        // Automatically enforce amortized FIFO cap on ingest when background eviction thread is disabled.
        if g.cfg.max_mb > 0.0 && !g.cfg.enable_bg_eviction {
            let _ = g.evict_fifo_if_needed(4_000);
        }
        Ok(filtered.len())
    }

    /// Chunk, deduplicate, compress, and index text into paged memory.
    pub fn ingest(&self, text: &str, opts: IngestOptions<'_>) -> Result<usize> {
        let (chunk_chars, overlap_chars) = {
            let g = self.inner.lock().unwrap();
            (g.cfg.chunk_chars, g.cfg.chunk_overlap_chars)
        };
        let chunks = fine_chunk_text(text, chunk_chars, overlap_chars, opts.header);
        self.ingest_chunks(&chunks, opts)
    }

    fn dense_cids(&self, query: &str, limit: usize, ref_prefix: Option<&str>) -> Result<Vec<(i64, f64)>> {
        let Some(ref emb) = self.embedder else {
            return Ok(Vec::new());
        };
        let (total_vecs, dense_dim) = {
            let g = self.inner.lock().unwrap();
            (g.total_vecs, g.cfg.dense_dim)
        };
        if total_vecs == 0 {
            return Ok(Vec::new());
        }
        let q_vecs = emb.encode(&[query], true)?;
        let q_i8 = quantize_int8(&q_vecs[0], dense_dim);
        let q_bytes = i8_slice_as_u8(&q_i8);
        let pfx_clean = ref_prefix.map(|s| s.trim()).filter(|s| !s.is_empty());

        let t0 = Instant::now();
        let mut g = self.inner.lock().unwrap();
        let out: Vec<(i64, f64)> = if let Some(pfx) = pfx_clean {
            // Try sqlite-vec rowid IN (prefix subquery) first; fall back to bounded over-fetch + filter.
            let scoped_res: std::result::Result<Vec<(i64, f64)>, rusqlite::Error> =
                if let Some(upper) = prefix_upper_bound(pfx) {
                    g.conn
                        .prepare(
                            "SELECT rowid, distance FROM l3_vec WHERE embedding MATCH vec_int8(?1) AND k = ?2 AND rowid IN (SELECT cid FROM l3_chunks WHERE ref >= ?3 AND ref < ?4)",
                        )
                        .and_then(|mut stmt| {
                            let rows = stmt.query_map(params![q_bytes, limit as i64, pfx, upper], |r| {
                                Ok((r.get::<_, i64>(0)?, 1.0 - r.get::<_, f64>(1)?))
                            })?;
                            let mut v = Vec::new();
                            for r in rows {
                                v.push(r?);
                            }
                            Ok(v)
                        })
                } else {
                    Err(rusqlite::Error::InvalidQuery)
                };
            match scoped_res {
                Ok(v) => v,
                Err(_) => {
                    let over_k = total_vecs.min(limit.saturating_mul(16).max(512));
                    let mut stmt = g.conn.prepare(
                        "SELECT v.rowid, v.distance, c.ref FROM l3_vec v JOIN l3_chunks c ON c.cid = v.rowid WHERE v.embedding MATCH vec_int8(?1) AND k = ?2",
                    )?;
                    let rows = stmt.query_map(params![q_bytes, over_k as i64], |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            1.0 - r.get::<_, f64>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    })?;
                    let mut v = Vec::new();
                    for r in rows {
                        let (cid, sim, rref) = r?;
                        if rref.starts_with(pfx) {
                            v.push((cid, sim));
                            if v.len() >= limit {
                                break;
                            }
                        }
                    }
                    v
                }
            }
        } else {
            let mut stmt = g.conn.prepare(
                "SELECT rowid, distance FROM l3_vec WHERE embedding MATCH vec_int8(?1) AND k = ?2",
            )?;
            let rows = stmt.query_map(params![q_bytes, limit as i64], |r| {
                Ok((r.get::<_, i64>(0)?, 1.0 - r.get::<_, f64>(1)?))
            })?;
            let mut v = Vec::new();
            for r in rows {
                v.push(r?);
            }
            v
        };
        g.last_vec_query_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }

    /// Unified RRF candidate scorer shared by `l3_search` and `search_adaptive`,
    /// supporting optional recency boost and `ref_prefix` scoping.
    fn score_l3_candidates(
        &self,
        query: &str,
        mode: &str,
        recency_weight: Option<f64>,
        ref_prefix: Option<&str>,
    ) -> Result<(Vec<(i64, f64)>, Vec<String>)> {
        let t0 = Instant::now();
        let (bm_w, dn_w) = query_fusion_weights(query);
        let rrf_k = 40.0;
        let mut scores: HashMap<i64, f64> = HashMap::new();
        let q_terms = extract_content_words(query);
        let pfx_clean = ref_prefix.map(|s| s.trim()).filter(|s| !s.is_empty());

        if mode == "bm25" || mode == "hybrid" {
            let bm_hits = self.inner.lock().unwrap().bm25_cids(&q_terms, 60, pfx_clean);
            for (rank, cid) in bm_hits.into_iter().enumerate() {
                *scores.entry(cid).or_insert(0.0) += bm_w / (rrf_k + (rank as f64) + 1.0);
            }
        }
        if mode == "dense" || mode == "hybrid" {
            for (rank, (cid, sim)) in self.dense_cids(query, 60, pfx_clean)?.into_iter().enumerate() {
                *scores.entry(cid).or_insert(0.0) +=
                    dn_w / (rrf_k + (rank as f64) + 1.0) + 0.06 * sim.max(0.0);
            }
        }

        let (eff_recency, max_cid_f) = {
            let g = self.inner.lock().unwrap();
            (
                recency_weight.unwrap_or(g.cfg.recency_weight).max(0.0),
                (g.next_cid - 1).max(1) as f64,
            )
        };

        if !scores.is_empty() && (eff_recency > 0.0 || pfx_clean.is_some()) {
            let cids: Vec<i64> = scores.keys().copied().collect();
            let meta_map: HashMap<i64, (String, i64)> = {
                let g = self.inner.lock().unwrap();
                let placeholders = vec!["?"; cids.len()].join(",");
                let sql = format!(
                    "SELECT cid, ref, last_seen_seq FROM l3_chunks WHERE cid IN ({})",
                    placeholders
                );
                let mut stmt = g.conn.prepare(&sql)?;
                let rows = stmt.query_map(rusqlite::params_from_iter(cids.iter()), |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?))
                })?;
                let mut m = HashMap::with_capacity(cids.len());
                for row in rows {
                    let (cid, rref, lseq) = row?;
                    m.insert(cid, (rref, lseq));
                }
                m
            };
            scores.retain(|cid, sc| {
                let Some((rref, lseq)) = meta_map.get(cid) else {
                    return false;
                };
                if let Some(pfx) = pfx_clean {
                    if !rref.starts_with(pfx) {
                        return false;
                    }
                }
                if eff_recency > 0.0 {
                    let eff_pos = (*cid).max(*lseq).max(1) as f64;
                    let norm_pos = (eff_pos / max_cid_f).clamp(0.0, 1.0);
                    *sc *= 1.0 + eff_recency * norm_pos;
                }
                true
            });
        }

        let mut ranked: Vec<(i64, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        {
            let mut g = self.inner.lock().unwrap();
            g.search_calls += 1;
            if ranked.is_empty() {
                g.search_zero_hits += 1;
            }
            g.total_search_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok((ranked, q_terms))
    }

    /// Unified hybrid RRF search covering both active pointer search (`window == 0`)
    /// and passive expanded retrieval (`window > 0`, overlap merging, `max_chars`, `multihop`, `best_last`).
    pub fn search(&self, query: &str, opts: SearchOptions<'_>) -> Result<Vec<SearchHit>> {
        let top_k = opts.top_k.max(1);
        let (ranked, q_terms) =
            self.score_l3_candidates(query, opts.mode, opts.recency_weight, opts.source_prefix)?;
        if ranked.is_empty() {
            return Ok(Vec::new());
        }

        let make_snippet = |txt: &str, max_c: usize| -> String {
            let flat = txt.replace('\n', " ");
            let trimmed = flat.trim();
            if trimmed.chars().count() > max_c {
                let s: String = trimmed.chars().take(max_c.saturating_sub(3)).collect();
                format!("{}...", s.trim_end())
            } else {
                trimmed.to_string()
            }
        };

        // Fast path: single-chunk hits (active tool-calling mode)
        if opts.window == 0 && !opts.multihop && opts.max_chars.is_none() {
            let mut sliced = ranked;
            sliced.truncate(top_k);
            let cids: Vec<i64> = sliced.iter().map(|(c, _)| *c).collect();
            let text_map = self.inner.lock().unwrap().fetch_texts(&cids)?;
            let mut out = Vec::with_capacity(sliced.len());
            for (cid, sc) in sliced {
                if let Some((txt, seq_pos, source)) = text_map.get(&cid) {
                    out.push(SearchHit {
                        cid,
                        cid_lo: cid,
                        cid_hi: cid,
                        source: source.clone(),
                        seq_pos: *seq_pos,
                        score: (sc * 100_000.0).round() / 100_000.0,
                        snippet: make_snippet(txt, opts.snippet_chars),
                        text: txt.clone(),
                    });
                }
            }
            if opts.best_last {
                out.reverse();
            }
            return Ok(out);
        }

        // Expanded / budgeted / multihop path (passive pre-retrieval or window > 0)
        let cfg = self.inner.lock().unwrap().cfg.clone();
        let top_score = ranked[0].1;
        let mut anchors: Vec<(i64, f64)> = Vec::new();
        for (cid, sc) in ranked.into_iter().take(top_k) {
            if anchors.len() < 3 || sc >= top_score * cfg.min_rel_score {
                anchors.push((cid, sc));
            }
        }

        let pfx_clean = opts.source_prefix.map(|s| s.trim()).filter(|s| !s.is_empty());
        if opts.multihop && cfg.multihop_depth > 0 {
            let mut seen_cids: HashSet<i64> = anchors.iter().map(|(c, _)| *c).collect();
            let mut seen_terms: HashSet<String> = q_terms.iter().cloned().collect();
            let mut frontier: Vec<i64> = anchors.iter().take(4).map(|(c, _)| *c).collect();
            for _ in 0..cfg.multihop_depth {
                let f_map = self.inner.lock().unwrap().fetch_texts(&frontier)?;
                let mut hop_terms = Vec::new();
                for cid in &frontier {
                    if let Some((txt, _, _)) = f_map.get(cid) {
                        for tok in extract_var_links(txt) {
                            if !is_stopword(&tok) && seen_terms.insert(tok.clone()) {
                                hop_terms.push(tok);
                            }
                        }
                    }
                }
                if hop_terms.is_empty() {
                    break;
                }
                let next_cids: Vec<i64> = self
                    .inner
                    .lock()
                    .unwrap()
                    .bm25_cids(&hop_terms, 16, pfx_clean)
                    .into_iter()
                    .filter(|c| !seen_cids.contains(c))
                    .take(4)
                    .collect();
                if next_cids.is_empty() {
                    break;
                }
                for &nc in &next_cids {
                    seen_cids.insert(nc);
                    anchors.push((nc, top_score * 0.85));
                }
                frontier = next_cids;
            }
        }

        let n_rad = opts.window as i64;
        // (lo, hi, best_score, best_anchor_cid)
        let mut raw_spans: Vec<(i64, i64, f64, i64)> = anchors
            .iter()
            .map(|(c, sc)| ((*c - n_rad).max(1), *c + n_rad, *sc, *c))
            .collect();
        raw_spans.sort_by_key(|x| x.0);

        let mut merged: Vec<(i64, i64, f64, i64)> = Vec::new();
        for (lo, hi, sc, anchor) in raw_spans {
            if let Some(last) = merged.last_mut() {
                if lo <= last.1 + 1 {
                    last.1 = last.1.max(hi);
                    if sc > last.2 {
                        last.2 = sc;
                        last.3 = anchor;
                    }
                    continue;
                }
            }
            merged.push((lo, hi, sc, anchor));
        }

        let mut all_need: Vec<i64> = Vec::new();
        for &(lo, hi, _, _) in &merged {
            for c in lo..=hi {
                all_need.push(c);
            }
        }
        all_need.sort_unstable();
        all_need.dedup();
        let text_map = self.inner.lock().unwrap().fetch_texts(&all_need)?;

        merged.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let m_chars = opts.max_chars.unwrap_or(usize::MAX);
        let mut out = Vec::new();
        let mut used = 0usize;
        for (lo, hi, sc, anchor_cid) in merged {
            let mut parts = Vec::new();
            let mut actual_lo: Option<i64> = None;
            let mut actual_hi: i64 = lo;
            let mut first_meta: Option<(i64, String)> = None;
            for c in lo..=hi {
                if let Some((txt, seq_pos, source)) = text_map.get(&c) {
                    if let Some(pfx) = pfx_clean {
                        if !source.starts_with(pfx) {
                            continue;
                        }
                    }
                    if actual_lo.is_none() {
                        actual_lo = Some(c);
                        first_meta = Some((*seq_pos, source.clone()));
                    }
                    actual_hi = c;
                    parts.push(txt.as_str());
                }
            }
            if parts.is_empty() {
                continue;
            }
            let joined = parts.join("\n");
            if used + joined.len() > m_chars && !out.is_empty() {
                continue;
            }
            let (seq_pos, source) = first_meta.unwrap();
            used += joined.len() + 8;
            out.push(SearchHit {
                cid: anchor_cid,
                cid_lo: actual_lo.unwrap_or(lo),
                cid_hi: actual_hi,
                source,
                seq_pos,
                score: (sc * 100_000.0).round() / 100_000.0,
                snippet: make_snippet(&joined, opts.snippet_chars),
                text: joined,
            });
        }

        if opts.best_last {
            out.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal));
        }
        Ok(out)
    }

    /// Instant O(log N) primary-key range read around chunk `cid`.
    pub fn expand(
        &self,
        cid: i64,
        before: usize,
        after: usize,
        max_chars: usize,
    ) -> Result<ExpandSpan> {
        let bef = before.min(12) as i64;
        let aft = after.min(12) as i64;
        let lo = (cid - bef).max(1);
        let hi = cid + aft;

        let rows: Vec<(i64, i64, String, Vec<u8>)> = {
            let g = self.inner.lock().unwrap();
            let mut stmt = g.conn.prepare(
                "SELECT cid, seq_pos, ref, text_z FROM l3_chunks WHERE cid BETWEEN ?1 AND ?2 ORDER BY cid ASC",
            )?;
            let mapped = stmt.query_map(params![lo, hi], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?;
            let mut v = Vec::new();
            for r in mapped {
                v.push(r?);
            }
            v
        };

        let mut chunks_out = Vec::new();
        let mut parts = Vec::new();
        let mut used = 0usize;
        for (c, seq_pos, source, blob) in rows {
            let txt = zlib_decompress(&blob)?;
            let entry = format!("[cid={}] {}", c, txt);
            if used + entry.len() > max_chars && !parts.is_empty() {
                break;
            }
            used += entry.len() + 1;
            parts.push(entry);
            chunks_out.push(ChunkEntry {
                cid: c,
                source,
                seq_pos,
                text: txt,
            });
        }
        let cid_lo = chunks_out.first().map(|c| c.cid).unwrap_or(lo);
        let cid_hi = chunks_out.last().map(|c| c.cid).unwrap_or(hi);
        Ok(ExpandSpan {
            cid,
            cid_lo,
            cid_hi,
            chunks: chunks_out,
            text: parts.join("\n"),
        })
    }
}

impl Drop for CogCacheStore {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.bg_thread.take() {
            let _ = h.join();
        }
    }
}
