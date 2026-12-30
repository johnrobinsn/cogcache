use crate::embedder::Embedder;
use crate::error::Result;
use crate::store::{CogCacheConfig, CogCacheStore};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct SessionEntry {
    store: Arc<CogCacheStore>,
    last_touch: Instant,
}

/// Multi-session manager providing isolated ephemeral `:memory:` CogCache stores per session,
/// sharing a single thread-safe Embedder with LRU session eviction and snapshot export/import.
pub struct CogCacheManager {
    default_cfg: CogCacheConfig,
    embedder: Option<Arc<dyn Embedder>>,
    max_sessions: usize,
    sessions: Mutex<HashMap<String, SessionEntry>>,
}

impl CogCacheManager {
    pub fn new(
        default_cfg: CogCacheConfig,
        embedder: Option<Arc<dyn Embedder>>,
        max_sessions: usize,
    ) -> Self {
        Self {
            default_cfg,
            embedder,
            max_sessions: max_sessions.max(1),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Create a multi-session manager backed by the process-wide shared CPU ONNX embedder.
    #[cfg(feature = "onnx")]
    pub fn new_default(default_cfg: CogCacheConfig, max_sessions: usize) -> Result<Self> {
        let emb = crate::embedder::onnx_embedder::OnnxEmbeddingGemma2::shared_default()?;
        Ok(Self::new(default_cfg, Some(emb), max_sessions))
    }

    pub fn get_or_create(&self, session_id: &str) -> Result<Arc<CogCacheStore>> {
        let mut map = self.sessions.lock().unwrap();
        if let Some(entry) = map.get_mut(session_id) {
            entry.last_touch = Instant::now();
            return Ok(Arc::clone(&entry.store));
        }
        if map.len() >= self.max_sessions {
            if let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, v)| v.last_touch)
                .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_key);
            }
        }
        let store = Arc::new(CogCacheStore::open_in_memory(
            self.default_cfg.clone(),
            self.embedder.clone(),
        )?);
        map.insert(
            session_id.to_string(),
            SessionEntry {
                store: Arc::clone(&store),
                last_touch: Instant::now(),
            },
        );
        Ok(store)
    }

    pub fn restore_session(&self, session_id: &str, snapshot: &[u8]) -> Result<Arc<CogCacheStore>> {
        let store = Arc::new(CogCacheStore::from_snapshot(
            snapshot,
            self.default_cfg.clone(),
            self.embedder.clone(),
        )?);
        let mut map = self.sessions.lock().unwrap();
        map.insert(
            session_id.to_string(),
            SessionEntry {
                store: Arc::clone(&store),
                last_touch: Instant::now(),
            },
        );
        Ok(store)
    }

    pub fn remove(&self, session_id: &str) -> bool {
        self.sessions.lock().unwrap().remove(session_id).is_some()
    }

    pub fn list_sessions(&self) -> Vec<String> {
        self.sessions.lock().unwrap().keys().cloned().collect()
    }
}
