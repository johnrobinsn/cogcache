use cogcache_core::{
    CogCacheConfig, CogCacheError, CogCacheManager, CogCacheStore, CogCacheToolKit, Embedder,
    IngestOptions, NoteOptions, OnnxEmbedderConfig, OnnxEmbeddingGemma2, SearchOptions,
    ToolKitConfig,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::path::PathBuf;
use std::sync::Arc;

fn to_py_err(e: CogCacheError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

enum EmbedderArg {
    Auto,
    None,
    Custom(Arc<dyn Embedder>),
}

impl<'py> FromPyObject<'py> for EmbedderArg {
    fn extract_bound(ob: &Bound<'py, PyAny>) -> PyResult<Self> {
        if ob.is_none() {
            return Ok(EmbedderArg::None);
        }
        if let Ok(s) = ob.extract::<String>() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "auto" => Ok(EmbedderArg::Auto),
                "none" | "off" | "" => Ok(EmbedderArg::None),
                other => Err(PyValueError::new_err(format!(
                    "invalid embedder={other:?}: expected 'auto', None/'none', or an OnnxEmbedder instance"
                ))),
            };
        }
        if let Ok(py_emb) = ob.extract::<PyRef<'py, PyOnnxEmbedder>>() {
            return Ok(EmbedderArg::Custom(Arc::clone(&py_emb.inner)));
        }
        Err(PyTypeError::new_err(
            "embedder must be 'auto', None, or an OnnxEmbedder instance",
        ))
    }
}

impl EmbedderArg {
    fn resolve(self) -> PyResult<Option<Arc<dyn Embedder>>> {
        match self {
            EmbedderArg::Auto => {
                let emb = OnnxEmbeddingGemma2::shared_default().map_err(to_py_err)?;
                Ok(Some(emb))
            }
            EmbedderArg::None => Ok(None),
            EmbedderArg::Custom(emb) => Ok(Some(emb)),
        }
    }
}

fn note_to_pydict<'py>(py: Python<'py>, n: cogcache_core::Note) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("key", n.key)?;
    d.set_item("title", n.title)?;
    d.set_item("status", n.status)?;
    d.set_item("priority", n.priority)?;
    d.set_item("constraints", n.constraints)?;
    d.set_item("body", n.body)?;
    d.set_item("updated_seq", n.updated_seq)?;
    Ok(d)
}

#[pyclass(name = "OnnxEmbedder")]
#[derive(Clone)]
pub struct PyOnnxEmbedder {
    inner: Arc<dyn Embedder>,
}

#[pymethods]
impl PyOnnxEmbedder {
    /// Load CPU ONNX EmbeddingGemma-2 (auto-downloads from HuggingFace if not cached; 0 MB GPU VRAM).
    /// Most users do not need to construct this directly: `CogCache()` defaults to `embedder="auto"`.
    #[new]
    #[pyo3(signature = (hf_repo=None, local_dir=None, hf_token=None, intra_threads=4, batch_size=16, max_seq_len=512))]
    fn new(
        hf_repo: Option<String>,
        local_dir: Option<String>,
        hf_token: Option<String>,
        intra_threads: usize,
        batch_size: usize,
        max_seq_len: usize,
    ) -> PyResult<Self> {
        let mut cfg = OnnxEmbedderConfig::default();
        if let Some(r) = hf_repo {
            cfg.hf_repo = r;
        }
        if let Some(d) = local_dir {
            cfg.local_dir = Some(PathBuf::from(d));
        }
        cfg.hf_token = hf_token;
        cfg.intra_threads = intra_threads;
        cfg.batch_size = batch_size;
        cfg.max_seq_len = max_seq_len;
        let emb = OnnxEmbeddingGemma2::load(cfg).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(emb),
        })
    }

    #[pyo3(signature = (texts, is_query=false))]
    fn encode(&self, texts: Vec<String>, is_query: bool) -> PyResult<Vec<Vec<f32>>> {
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        self.inner.encode(&refs, is_query).map_err(to_py_err)
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }
}

#[pyclass(name = "CogCache")]
pub struct PyCogCache {
    store: Arc<CogCacheStore>,
}

#[pymethods]
impl PyCogCache {
    #[new]
    #[pyo3(signature = (
        max_mb=64.0,
        recency_weight=0.0,
        chunk_chars=380,
        chunk_overlap_chars=40,
        dedup_chunks=true,
        enable_bg_eviction=false,
        high_watermark=1.10,
        low_watermark=0.95,
        db_path=None,
        wal_checkpoint_every=64,
        dense_dim=768,
        embedder=EmbedderArg::Auto
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_mb: f64,
        recency_weight: f64,
        chunk_chars: usize,
        chunk_overlap_chars: usize,
        dedup_chunks: bool,
        enable_bg_eviction: bool,
        high_watermark: f64,
        low_watermark: f64,
        db_path: Option<String>,
        wal_checkpoint_every: usize,
        dense_dim: usize,
        embedder: EmbedderArg,
    ) -> PyResult<Self> {
        let mut cfg = CogCacheConfig::default();
        cfg.max_mb = max_mb;
        cfg.recency_weight = recency_weight;
        cfg.chunk_chars = chunk_chars;
        cfg.chunk_overlap_chars = chunk_overlap_chars;
        cfg.dedup_chunks = dedup_chunks;
        cfg.enable_bg_eviction = enable_bg_eviction;
        cfg.high_watermark = high_watermark;
        cfg.low_watermark = low_watermark;
        cfg.wal_checkpoint_every = wal_checkpoint_every;
        cfg.dense_dim = dense_dim;
        let p = db_path.map(PathBuf::from);
        let emb = embedder.resolve()?;
        let store = CogCacheStore::open(p.as_deref(), cfg, emb).map_err(to_py_err)?;
        Ok(Self {
            store: Arc::new(store),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (snapshot, max_mb=64.0, recency_weight=0.0, embedder=EmbedderArg::Auto))]
    fn from_snapshot(
        snapshot: &[u8],
        max_mb: f64,
        recency_weight: f64,
        embedder: EmbedderArg,
    ) -> PyResult<Self> {
        let mut cfg = CogCacheConfig::default();
        cfg.max_mb = max_mb;
        cfg.recency_weight = recency_weight;
        let emb = embedder.resolve()?;
        let store = CogCacheStore::from_snapshot(snapshot, cfg, emb).map_err(to_py_err)?;
        Ok(Self {
            store: Arc::new(store),
        })
    }

    // ---- Ingest & Search ----

    #[pyo3(signature = (text, source="stream", header="", pinned=false, embed=true, thread_id=""))]
    fn ingest(
        &self,
        text: &str,
        source: &str,
        header: &str,
        pinned: bool,
        embed: bool,
        thread_id: &str,
    ) -> PyResult<usize> {
        self.store
            .ingest(
                text,
                IngestOptions {
                    source,
                    header,
                    pinned,
                    embed,
                    thread_id,
                },
            )
            .map_err(to_py_err)
    }

    #[pyo3(signature = (chunks, source="stream", pinned=false, embed=true, thread_id=""))]
    fn ingest_chunks(
        &self,
        chunks: Vec<(String, i64)>,
        source: &str,
        pinned: bool,
        embed: bool,
        thread_id: &str,
    ) -> PyResult<usize> {
        self.store
            .ingest_chunks(
                &chunks,
                IngestOptions {
                    source,
                    header: "",
                    pinned,
                    embed,
                    thread_id,
                },
            )
            .map_err(to_py_err)
    }

    #[pyo3(signature = (
        query,
        top_k=6,
        source_prefix=None,
        window=0,
        max_chars=None,
        recency_weight=None,
        mode="hybrid",
        best_last=false,
        multihop=false,
        snippet_chars=280
    ))]
    #[allow(clippy::too_many_arguments)]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        top_k: usize,
        source_prefix: Option<&str>,
        window: usize,
        max_chars: Option<usize>,
        recency_weight: Option<f64>,
        mode: &str,
        best_last: bool,
        multihop: bool,
        snippet_chars: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let hits = self
            .store
            .search(
                query,
                SearchOptions {
                    top_k,
                    source_prefix,
                    window,
                    max_chars,
                    recency_weight,
                    mode,
                    best_last,
                    multihop,
                    snippet_chars,
                },
            )
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("cid", h.cid)?;
            d.set_item("cid_lo", h.cid_lo)?;
            d.set_item("cid_hi", h.cid_hi)?;
            d.set_item("source", h.source)?;
            d.set_item("seq_pos", h.seq_pos)?;
            d.set_item("score", h.score)?;
            d.set_item("snippet", h.snippet)?;
            d.set_item("text", h.text)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (cid, before=2, after=2, max_chars=6000))]
    fn expand<'py>(
        &self,
        py: Python<'py>,
        cid: i64,
        before: usize,
        after: usize,
        max_chars: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let nb = self.store.expand(cid, before, after, max_chars).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("cid", nb.cid)?;
        d.set_item("cid_lo", nb.cid_lo)?;
        d.set_item("cid_hi", nb.cid_hi)?;
        d.set_item("text", nb.text)?;
        let chunks = PyList::empty(py);
        for ch in nb.chunks {
            let cd = PyDict::new(py);
            cd.set_item("cid", ch.cid)?;
            cd.set_item("source", ch.source)?;
            cd.set_item("seq_pos", ch.seq_pos)?;
            cd.set_item("text", ch.text)?;
            chunks.append(cd)?;
        }
        d.set_item("chunks", chunks)?;
        Ok(d)
    }

    // ---- Working Notes ----

    #[pyo3(signature = (key, title, body, constraints=None, priority="p1", status="active", updated_seq=0))]
    #[allow(clippy::too_many_arguments)]
    fn set_note(
        &self,
        key: &str,
        title: &str,
        body: &str,
        constraints: Option<Vec<String>>,
        priority: &str,
        status: &str,
        updated_seq: i64,
    ) -> PyResult<()> {
        let cons = constraints.unwrap_or_default();
        self.store
            .set_note(
                key,
                title,
                body,
                NoteOptions {
                    constraints: &cons,
                    priority,
                    status,
                    updated_seq,
                },
            )
            .map_err(to_py_err)
    }

    fn get_note<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        let opt = self.store.get_note(key).map_err(to_py_err)?;
        match opt {
            None => Ok(None),
            Some(n) => Ok(Some(note_to_pydict(py, n)?)),
        }
    }

    #[pyo3(signature = (query="", active_only=false, limit=None))]
    fn search_notes<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        active_only: bool,
        limit: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let hits = self
            .store
            .search_notes(query, active_only, limit)
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for n in hits {
            list.append(note_to_pydict(py, n)?)?;
        }
        Ok(list)
    }

    fn set_note_status(&self, key: &str, status: &str) -> PyResult<bool> {
        self.store.set_note_status(key, status).map_err(to_py_err)
    }

    fn delete_note(&self, key: &str) -> PyResult<bool> {
        self.store.delete_note(key).map_err(to_py_err)
    }

    #[pyo3(signature = (active_only=true, max_items=Some(16)))]
    fn render_notes(&self, active_only: bool, max_items: Option<usize>) -> PyResult<String> {
        self.store
            .render_notes(active_only, max_items)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (key="outline", title="Memory Outline", max_entries=32))]
    fn build_outline_note(&self, key: &str, title: &str, max_entries: usize) -> PyResult<String> {
        self.store
            .build_outline_note(key, title, max_entries)
            .map_err(to_py_err)
    }

    // ---- Lifecycle & Telemetry ----

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let b = self.store.snapshot().map_err(to_py_err)?;
        Ok(PyBytes::new(py, &b))
    }

    #[pyo3(signature = (batch_rows=4000))]
    fn evict_if_needed(&self, batch_rows: usize) -> PyResult<usize> {
        self.store.evict_if_needed(batch_rows).map_err(to_py_err)
    }

    fn checkpoint_wal(&self) -> PyResult<()> {
        self.store.checkpoint_wal().map_err(to_py_err)
    }

    fn set_max_mb(&self, max_mb: f64) {
        self.store.set_max_mb(max_mb);
    }

    fn used_bytes(&self) -> PyResult<u64> {
        self.store.used_bytes().map_err(to_py_err)
    }

    fn disk_bytes(&self) -> PyResult<u64> {
        self.store.disk_bytes().map_err(to_py_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.store.stats().map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("is_memory", s.is_memory)?;
        d.set_item("notes", s.notes)?;
        d.set_item("chunks", s.chunks)?;
        d.set_item("vectors", s.vectors)?;
        d.set_item("next_cid", s.next_cid)?;
        d.set_item("used_bytes", s.used_bytes)?;
        d.set_item("disk_bytes", s.disk_bytes)?;
        d.set_item("evicted_rows", s.evicted_rows)?;
        d.set_item("evict_runs", s.evict_runs)?;
        d.set_item("last_vec_query_ms", s.last_vec_query_ms)?;
        d.set_item("dedup_skipped", s.dedup_skipped)?;
        d.set_item("search_calls", s.search_calls)?;
        d.set_item("search_zero_hits", s.search_zero_hits)?;
        d.set_item("avg_search_ms", s.avg_search_ms)?;
        d.set_item("avg_ingest_ms", s.avg_ingest_ms)?;
        Ok(d)
    }

    /// Create a framework-agnostic LLM tool-calling adapter over this store.
    #[pyo3(signature = (
        include_notes=false,
        auto_expand_top=1,
        max_tool_chars=4000,
        max_top_k=8,
        max_expand_radius=6,
        search_mode="hybrid",
        snippet_chars=320,
        source_prefix=None,
        recency_weight=None,
        max_prompt_notes=16,
        tool_prefix="memory_"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn toolkit(
        &self,
        include_notes: bool,
        auto_expand_top: usize,
        max_tool_chars: usize,
        max_top_k: usize,
        max_expand_radius: usize,
        search_mode: &str,
        snippet_chars: usize,
        source_prefix: Option<String>,
        recency_weight: Option<f64>,
        max_prompt_notes: usize,
        tool_prefix: &str,
    ) -> PyToolKit {
        let cfg = ToolKitConfig {
            tool_prefix: tool_prefix.to_string(),
            include_notes,
            auto_expand_top,
            max_tool_chars,
            max_top_k,
            max_expand_radius,
            search_mode: search_mode.to_string(),
            snippet_chars,
            source_prefix,
            recency_weight,
            max_prompt_notes,
        };
        PyToolKit {
            inner: CogCacheToolKit::new(Arc::clone(&self.store), cfg),
        }
    }
}

#[pyclass(name = "ToolKit")]
pub struct PyToolKit {
    inner: CogCacheToolKit,
}

#[pymethods]
impl PyToolKit {
    #[new]
    #[pyo3(signature = (
        store,
        include_notes=false,
        auto_expand_top=1,
        max_tool_chars=4000,
        max_top_k=8,
        max_expand_radius=6,
        search_mode="hybrid",
        snippet_chars=320,
        source_prefix=None,
        recency_weight=None,
        max_prompt_notes=16,
        tool_prefix="memory_"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        store: &PyCogCache,
        include_notes: bool,
        auto_expand_top: usize,
        max_tool_chars: usize,
        max_top_k: usize,
        max_expand_radius: usize,
        search_mode: &str,
        snippet_chars: usize,
        source_prefix: Option<String>,
        recency_weight: Option<f64>,
        max_prompt_notes: usize,
        tool_prefix: &str,
    ) -> Self {
        store.toolkit(
            include_notes,
            auto_expand_top,
            max_tool_chars,
            max_top_k,
            max_expand_radius,
            search_mode,
            snippet_chars,
            source_prefix,
            recency_weight,
            max_prompt_notes,
            tool_prefix,
        )
    }

    fn tool_names(&self) -> Vec<String> {
        self.inner.tool_names()
    }

    fn handles_tool(&self, name: &str) -> bool {
        self.inner.handles_tool(name)
    }

    /// Return native Python tool schemas (`list[dict]`) for `"openai"`, `"anthropic"`, or `"mcp"`.
    #[pyo3(signature = (format="openai"))]
    fn schemas<'py>(&self, py: Python<'py>, format: &str) -> PyResult<Bound<'py, PyAny>> {
        let js = self.inner.schemas_json(format).map_err(to_py_err)?;
        let json_mod = py.import("json")?;
        json_mod.call_method1("loads", (js,))
    }

    /// Return tool schemas as a serialized JSON string.
    #[pyo3(signature = (format="openai"))]
    fn schemas_json(&self, format: &str) -> PyResult<String> {
        self.inner.schemas_json(format).map_err(to_py_err)
    }

    /// Render compact system-prompt instructions, active working notes, and optional outline.
    #[pyo3(signature = (include_notes=true, include_outline=true, outline_key="outline"))]
    fn system_prompt(
        &self,
        include_notes: bool,
        include_outline: bool,
        outline_key: Option<&str>,
    ) -> PyResult<String> {
        self.inner
            .system_prompt(include_notes, include_outline, outline_key)
            .map_err(to_py_err)
    }

    /// Dispatch a tool call; `arguments` may be a JSON string, a Python `dict`, or `None`.
    #[pyo3(signature = (name, arguments=None))]
    fn call(
        &self,
        py: Python<'_>,
        name: &str,
        arguments: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        let args_json: String = match arguments {
            None => "{}".to_string(),
            Some(obj) if obj.is_none() => "{}".to_string(),
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    s
                } else {
                    let json_mod = py.import("json")?;
                    json_mod.call_method1("dumps", (obj,))?.extract::<String>()?
                }
            }
        };
        self.inner.call(name, &args_json).map_err(to_py_err)
    }

    fn next_turn(&self) -> i64 {
        self.inner.next_turn()
    }

    fn reset_seen(&self) {
        self.inner.reset_seen();
    }

    fn set_turn(&self, turn_seq: i64) {
        self.inner.set_turn(turn_seq);
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("turn_seq", s.turn_seq)?;
        d.set_item("seen_cids", s.seen_cids)?;
        d.set_item("total_calls", s.total_calls)?;
        d.set_item("search_calls", s.search_calls)?;
        d.set_item("expand_calls", s.expand_calls)?;
        d.set_item("note_calls", s.note_calls)?;
        Ok(d)
    }
}

#[pyclass(name = "CogCacheManager")]
pub struct PyCogCacheManager {
    mgr: CogCacheManager,
}

#[pymethods]
impl PyCogCacheManager {
    #[new]
    #[pyo3(signature = (
        max_sessions=64,
        max_mb=64.0,
        recency_weight=0.0,
        chunk_chars=380,
        chunk_overlap_chars=40,
        dedup_chunks=true,
        embedder=EmbedderArg::Auto
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_sessions: usize,
        max_mb: f64,
        recency_weight: f64,
        chunk_chars: usize,
        chunk_overlap_chars: usize,
        dedup_chunks: bool,
        embedder: EmbedderArg,
    ) -> PyResult<Self> {
        let mut cfg = CogCacheConfig::default();
        cfg.max_mb = max_mb;
        cfg.recency_weight = recency_weight;
        cfg.chunk_chars = chunk_chars;
        cfg.chunk_overlap_chars = chunk_overlap_chars;
        cfg.dedup_chunks = dedup_chunks;
        let emb = embedder.resolve()?;
        Ok(Self {
            mgr: CogCacheManager::new(cfg, emb, max_sessions),
        })
    }

    fn get_or_create(&self, session_id: &str) -> PyResult<PyCogCache> {
        let store = self.mgr.get_or_create(session_id).map_err(to_py_err)?;
        Ok(PyCogCache { store })
    }

    fn restore_session(&self, session_id: &str, snapshot: &[u8]) -> PyResult<PyCogCache> {
        let store = self
            .mgr
            .restore_session(session_id, snapshot)
            .map_err(to_py_err)?;
        Ok(PyCogCache { store })
    }

    fn remove(&self, session_id: &str) -> bool {
        self.mgr.remove(session_id)
    }

    fn list_sessions(&self) -> Vec<String> {
        self.mgr.list_sessions()
    }
}

#[pymodule]
fn cogcache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOnnxEmbedder>()?;
    m.add_class::<PyCogCache>()?;
    m.add_class::<PyCogCacheManager>()?;
    m.add_class::<PyToolKit>()?;
    Ok(())
}
