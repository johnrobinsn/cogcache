use cogcache_core::{
    CogCacheConfig, CogCacheError, CogCacheManager, CogCacheStore, Embedder, OnnxEmbedderConfig,
    OnnxEmbeddingGemma2,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::path::PathBuf;
use std::sync::Arc;

fn to_py_err(e: CogCacheError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyclass(name = "OnnxEmbedder")]
#[derive(Clone)]
pub struct PyOnnxEmbedder {
    inner: Arc<dyn Embedder>,
}

#[pymethods]
impl PyOnnxEmbedder {
    /// Load CPU ONNX EmbeddingGemma-2 (auto-downloads from HuggingFace if not cached; 0 MB GPU VRAM).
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
    #[pyo3(signature = (db_path=None, embedder=None, l3_max_mb=64.0, l3_high_watermark=1.10, l3_low_watermark=0.95, chunk_chars=380, chunk_overlap_chars=40, enable_bg_eviction=false, dense_dim=768, dedup_chunks=true, recency_weight=0.0, wal_checkpoint_every=64))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        db_path: Option<String>,
        embedder: Option<&PyOnnxEmbedder>,
        l3_max_mb: f64,
        l3_high_watermark: f64,
        l3_low_watermark: f64,
        chunk_chars: usize,
        chunk_overlap_chars: usize,
        enable_bg_eviction: bool,
        dense_dim: usize,
        dedup_chunks: bool,
        recency_weight: f64,
        wal_checkpoint_every: usize,
    ) -> PyResult<Self> {
        let mut cfg = CogCacheConfig::default();
        cfg.l3_max_mb = l3_max_mb;
        cfg.l3_high_watermark = l3_high_watermark;
        cfg.l3_low_watermark = l3_low_watermark;
        cfg.chunk_chars = chunk_chars;
        cfg.chunk_overlap_chars = chunk_overlap_chars;
        cfg.enable_bg_eviction = enable_bg_eviction;
        cfg.dense_dim = dense_dim;
        cfg.dedup_chunks = dedup_chunks;
        cfg.recency_weight = recency_weight;
        cfg.wal_checkpoint_every = wal_checkpoint_every;
        let p = db_path.map(PathBuf::from);
        let emb = embedder.map(|e| Arc::clone(&e.inner));
        let store = CogCacheStore::open(p.as_deref(), cfg, emb).map_err(to_py_err)?;
        Ok(Self {
            store: Arc::new(store),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (snapshot, embedder=None, l3_max_mb=64.0))]
    fn from_snapshot(
        snapshot: &[u8],
        embedder: Option<&PyOnnxEmbedder>,
        l3_max_mb: f64,
    ) -> PyResult<Self> {
        let mut cfg = CogCacheConfig::default();
        cfg.l3_max_mb = l3_max_mb;
        let emb = embedder.map(|e| Arc::clone(&e.inner));
        let store = CogCacheStore::from_snapshot(snapshot, cfg, emb).map_err(to_py_err)?;
        Ok(Self {
            store: Arc::new(store),
        })
    }

    #[pyo3(signature = (slug, title, body, status="active", priority="p1", constraints=None, updated_seq=0))]
    #[allow(clippy::too_many_arguments)]
    fn upsert_l2_thread(
        &self,
        slug: &str,
        title: &str,
        body: &str,
        status: &str,
        priority: &str,
        constraints: Option<Vec<String>>,
        updated_seq: i64,
    ) -> PyResult<()> {
        let cons = constraints.unwrap_or_default();
        self.store
            .upsert_l2_thread(slug, title, body, status, priority, &cons, updated_seq)
            .map_err(to_py_err)
    }

    fn get_l2_thread<'py>(&self, py: Python<'py>, slug: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        let opt = self.store.get_l2_thread(slug).map_err(to_py_err)?;
        match opt {
            None => Ok(None),
            Some(h) => {
                let d = PyDict::new(py);
                d.set_item("slug", h.slug)?;
                d.set_item("title", h.title)?;
                d.set_item("status", h.status)?;
                d.set_item("priority", h.priority)?;
                d.set_item("constraints", h.constraints)?;
                d.set_item("body", h.body)?;
                d.set_item("updated_seq", h.updated_seq)?;
                Ok(Some(d))
            }
        }
    }

    fn set_l2_status(&self, slug: &str, status: &str) -> PyResult<bool> {
        self.store.set_l2_status(slug, status).map_err(to_py_err)
    }

    fn delete_l2_thread(&self, slug: &str) -> PyResult<bool> {
        self.store.delete_l2_thread(slug).map_err(to_py_err)
    }

    #[pyo3(signature = (active_only=true, max_threads=None))]
    fn render_l1_directory(&self, active_only: bool, max_threads: Option<usize>) -> PyResult<String> {
        self.store
            .render_l1_directory_filtered(active_only, max_threads)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (query, limit=6, active_only=false))]
    fn search_l2<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        limit: usize,
        active_only: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let hits = self
            .store
            .search_l2_filtered(query, limit, active_only)
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("slug", h.slug)?;
            d.set_item("title", h.title)?;
            d.set_item("status", h.status)?;
            d.set_item("priority", h.priority)?;
            d.set_item("constraints", h.constraints)?;
            d.set_item("body", h.body)?;
            d.set_item("updated_seq", h.updated_seq)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (slug="l2-map", title="L3 Memory Map", max_entries=32))]
    fn build_l2_outline(&self, slug: &str, title: &str, max_entries: usize) -> PyResult<String> {
        self.store.build_l2_outline(slug, title, max_entries).map_err(to_py_err)
    }

    #[pyo3(signature = (text, ref_name="stream", thread_id="", header="", pinned=false, embed_dense=true))]
    fn ingest_l3_text(
        &self,
        text: &str,
        ref_name: &str,
        thread_id: &str,
        header: &str,
        pinned: bool,
        embed_dense: bool,
    ) -> PyResult<usize> {
        self.store
            .ingest_l3_text(text, ref_name, thread_id, header, pinned, embed_dense)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (chunks, ref_name="stream", thread_id="", pinned=false, embed_dense=true))]
    fn ingest_l3_chunks(
        &self,
        chunks: Vec<(String, i64)>,
        ref_name: &str,
        thread_id: &str,
        pinned: bool,
        embed_dense: bool,
    ) -> PyResult<usize> {
        self.store
            .ingest_l3_chunks(&chunks, ref_name, thread_id, pinned, embed_dense)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (query, top_k=6, mode="hybrid", snippet_chars=280, recency_weight=None, ref_prefix=None))]
    fn l3_search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        top_k: usize,
        mode: &str,
        snippet_chars: usize,
        recency_weight: Option<f64>,
        ref_prefix: Option<&str>,
    ) -> PyResult<Bound<'py, PyList>> {
        let hits = self
            .store
            .l3_search_opts(query, top_k, mode, snippet_chars, recency_weight, ref_prefix)
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("cid", h.cid)?;
            d.set_item("ref", h.r#ref)?;
            d.set_item("seq_pos", h.seq_pos)?;
            d.set_item("score", h.score)?;
            d.set_item("snippet", h.snippet)?;
            d.set_item("text", h.text)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (cid, before=2, after=2, max_chars=6000))]
    fn l3_read_neighbors<'py>(
        &self,
        py: Python<'py>,
        cid: i64,
        before: usize,
        after: usize,
        max_chars: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let nb = self.store.l3_read_neighbors(cid, before, after, max_chars).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("cid", nb.cid)?;
        d.set_item("cid_lo", nb.cid_lo)?;
        d.set_item("cid_hi", nb.cid_hi)?;
        d.set_item("text", nb.text)?;
        let chunks = PyList::empty(py);
        for ch in nb.chunks {
            let cd = PyDict::new(py);
            cd.set_item("cid", ch.cid)?;
            cd.set_item("ref", ch.r#ref)?;
            cd.set_item("seq_pos", ch.seq_pos)?;
            cd.set_item("text", ch.text)?;
            chunks.append(cd)?;
        }
        d.set_item("chunks", chunks)?;
        Ok(d)
    }

    #[pyo3(signature = (query, mode="hybrid", max_anchors=None, neighbor_radius=None, max_chars=None, best_last=None, multihop=false, recency_weight=None, ref_prefix=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_adaptive<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        mode: &str,
        max_anchors: Option<usize>,
        neighbor_radius: Option<usize>,
        max_chars: Option<usize>,
        best_last: Option<bool>,
        multihop: bool,
        recency_weight: Option<f64>,
        ref_prefix: Option<&str>,
    ) -> PyResult<Bound<'py, PyList>> {
        let spans = self
            .store
            .search_adaptive_opts(
                query,
                mode,
                max_anchors,
                neighbor_radius,
                max_chars,
                best_last,
                multihop,
                recency_weight,
                ref_prefix,
            )
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for s in spans {
            let d = PyDict::new(py);
            d.set_item("cid_lo", s.cid_lo)?;
            d.set_item("cid_hi", s.cid_hi)?;
            d.set_item("seq_pos", s.seq_pos)?;
            d.set_item("ref", s.r#ref)?;
            d.set_item("text", s.text)?;
            d.set_item("score", s.score)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (batch_rows=4000))]
    fn evict_fifo_if_needed(&self, batch_rows: usize) -> PyResult<usize> {
        self.store.evict_fifo_if_needed(batch_rows).map_err(to_py_err)
    }

    fn checkpoint_wal(&self) -> PyResult<()> {
        self.store.checkpoint_wal().map_err(to_py_err)
    }

    fn set_l3_max_mb(&self, max_mb: f64) {
        self.store.set_l3_max_mb(max_mb);
    }

    fn used_bytes(&self) -> PyResult<u64> {
        self.store.used_bytes().map_err(to_py_err)
    }

    fn disk_bytes(&self) -> PyResult<u64> {
        self.store.disk_bytes().map_err(to_py_err)
    }

    fn snapshot_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let b = self.store.snapshot_bytes().map_err(to_py_err)?;
        Ok(PyBytes::new(py, &b))
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.store.stats().map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("is_memory", s.is_memory)?;
        d.set_item("l2_threads", s.l2_threads)?;
        d.set_item("l3_chunks", s.l3_chunks)?;
        d.set_item("l3_vectors", s.l3_vectors)?;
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
}

#[pyclass(name = "CogCacheManager")]
pub struct PyCogCacheManager {
    mgr: CogCacheManager,
}

#[pymethods]
impl PyCogCacheManager {
    #[new]
    #[pyo3(signature = (embedder=None, max_sessions=64, l3_max_mb=64.0))]
    fn new(embedder: Option<&PyOnnxEmbedder>, max_sessions: usize, l3_max_mb: f64) -> Self {
        let mut cfg = CogCacheConfig::default();
        cfg.l3_max_mb = l3_max_mb;
        let emb = embedder.map(|e| Arc::clone(&e.inner));
        Self {
            mgr: CogCacheManager::new(cfg, emb, max_sessions),
        }
    }

    fn get_or_create(&self, session_id: &str) -> PyResult<PyCogCache> {
        let store = self.mgr.get_or_create(session_id).map_err(to_py_err)?;
        Ok(PyCogCache { store })
    }

    fn restore_session(&self, session_id: &str, snapshot: &[u8]) -> PyResult<PyCogCache> {
        let store = self.mgr.restore_session(session_id, snapshot).map_err(to_py_err)?;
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
    Ok(())
}
