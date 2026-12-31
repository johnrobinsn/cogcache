use crate::error::{CogCacheError, Result};

/// Trait implemented by any embedding backend (CPU ONNX EmbeddingGemma-2, custom callback, or mock).
pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn encode(&self, texts: &[&str], is_query: bool) -> Result<Vec<Vec<f32>>>;
}

#[cfg(feature = "onnx")]
pub mod onnx_embedder {
    use super::*;
    use ndarray::Array2;
    use once_cell::sync::{Lazy, OnceCell};
    use ort::environment::Environment;
    use ort::session::{
        builder::{AutoDevicePolicy, GraphOptimizationLevel},
        Session,
    };
    use ort::value::Tensor;
    use std::sync::Arc;

    static ORT_ENV: OnceCell<Environment> = OnceCell::new();
    static SHARED_DEFAULT_EMBEDDER: Lazy<Mutex<Option<Arc<dyn Embedder>>>> =
        Lazy::new(|| Mutex::new(None));

    fn get_ort_env() -> Result<&'static Environment> {
        ORT_ENV.get_or_try_init(|| {
            ort::init()
                .with_name("cogcache")
                .build()
                .map_err(|e| CogCacheError::Embedder(format!("ORT env init error: {}", e)))
        })
    }
    use std::fs::{self, File};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use tokenizers::Tokenizer;

    pub const DEFAULT_HF_REPO: &str = "johnrobinsn/cogcache-embeddinggemma-2-onnx";
    pub const FALLBACK_PUBLIC_HF_REPO: &str = "onnx-community/embeddinggemma-2-ONNX";
    pub const QUERY_PREFIX: &str = "task: search result | query: ";
    pub const DOC_PREFIX: &str = "title: none | text: ";

    #[derive(Debug, Clone)]
    pub struct OnnxEmbedderConfig {
        pub hf_repo: String,
        pub revision: String,
        pub model_file: String,
        pub data_file: Option<String>,
        pub tokenizer_file: String,
        pub cache_dir: Option<PathBuf>,
        pub local_dir: Option<PathBuf>,
        pub hf_token: Option<String>,
        pub max_seq_len: usize,
        pub batch_size: usize,
        pub intra_threads: usize,
        pub dim: usize,
    }

    impl Default for OnnxEmbedderConfig {
        fn default() -> Self {
            Self {
                hf_repo: DEFAULT_HF_REPO.to_string(),
                revision: "main".to_string(),
                model_file: "onnx/model_q4.onnx".to_string(),
                data_file: Some("onnx/model_q4.onnx_data".to_string()),
                tokenizer_file: "tokenizer.json".to_string(),
                cache_dir: None,
                local_dir: None,
                hf_token: None,
                max_seq_len: 512,
                batch_size: 16,
                intra_threads: 4,
                dim: 768,
            }
        }
    }

    fn resolve_hf_token(explicit: &Option<String>) -> Option<String> {
        if let Some(t) = explicit {
            if !t.trim().is_empty() {
                return Some(t.trim().to_string());
            }
        }
        for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
            if let Ok(v) = std::env::var(key) {
                if !v.trim().is_empty() {
                    return Some(v.trim().to_string());
                }
            }
        }
        if let Ok(hf_home) = std::env::var("HF_HOME") {
            let p = PathBuf::from(hf_home).join("token");
            if let Ok(tok) = fs::read_to_string(p) {
                let t = tok.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        if let Some(home) = dirs::home_dir() {
            for rel in [".cache/huggingface/token", ".huggingface/token"] {
                let p = home.join(rel);
                if let Ok(tok) = fs::read_to_string(p) {
                    let t = tok.trim();
                    if !t.is_empty() {
                        return Some(t.to_string());
                    }
                }
            }
        }
        None
    }

    fn default_cache_root() -> PathBuf {
        dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("cogcache")
            .join("models")
    }

    fn download_hf_file(
        repo: &str,
        revision: &str,
        rel_path: &str,
        dest: &Path,
        token: Option<&str>,
    ) -> Result<()> {
        if dest.exists() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            return Ok(());
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            repo, revision, rel_path
        );
        let mut req = ureq::get(&url).header("User-Agent", "cogcache-rs/0.2.0");
        if let Some(tok) = token {
            req = req.header("Authorization", &format!("Bearer {}", tok));
        }
        let mut resp = req
            .call()
            .map_err(|e| CogCacheError::Download(format!("Failed GET {}: {}", url, e)))?;

        let tmp = dest.with_extension("part");
        let mut out = File::create(&tmp)?;
        let mut reader = resp.body_mut().as_reader();
        let mut buf = [0u8; 65536];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
        }
        out.flush()?;
        drop(out);
        fs::rename(&tmp, dest)?;
        Ok(())
    }

    /// CPU ONNX Runtime EmbeddingGemma-2 (768d, 0 MB GPU VRAM, auto-downloads from HuggingFace).
    pub struct OnnxEmbeddingGemma2 {
        session: Mutex<Session>,
        tokenizer: Tokenizer,
        input_names: Vec<String>,
        output_name: String,
        output_is_3d: bool,
        cfg: OnnxEmbedderConfig,
    }

    impl OnnxEmbeddingGemma2 {
        /// Returns a process-wide shared default CPU ONNX embedder (`0 MB` GPU VRAM).
        /// Loaded lazily on first call and shared across all `CogCacheStore` / `CogCacheManager` instances.
        pub fn shared_default() -> Result<Arc<dyn Embedder>> {
            let mut guard = SHARED_DEFAULT_EMBEDDER.lock().unwrap();
            if let Some(ref emb) = *guard {
                return Ok(Arc::clone(emb));
            }
            let loaded: Arc<dyn Embedder> = Arc::new(Self::load(OnnxEmbedderConfig::default())?);
            *guard = Some(Arc::clone(&loaded));
            Ok(loaded)
        }

        pub fn load(cfg: OnnxEmbedderConfig) -> Result<Self> {
            let base_dir = if let Some(ref local) = cfg.local_dir {
                local.clone()
            } else {
                let root = cfg.cache_dir.clone().unwrap_or_else(default_cache_root);
                let repo_slug = cfg.hf_repo.replace('/', "--");
                let dir = root.join(repo_slug).join(&cfg.revision);
                let token = resolve_hf_token(&cfg.hf_token);
                download_hf_file(
                    &cfg.hf_repo,
                    &cfg.revision,
                    &cfg.tokenizer_file,
                    &dir.join(&cfg.tokenizer_file),
                    token.as_deref(),
                )?;
                download_hf_file(
                    &cfg.hf_repo,
                    &cfg.revision,
                    &cfg.model_file,
                    &dir.join(&cfg.model_file),
                    token.as_deref(),
                )?;
                if let Some(ref data_f) = cfg.data_file {
                    download_hf_file(
                        &cfg.hf_repo,
                        &cfg.revision,
                        data_f,
                        &dir.join(data_f),
                        token.as_deref(),
                    )?;
                }
                dir
            };

            let tok_path = base_dir.join(&cfg.tokenizer_file);
            let model_path = base_dir.join(&cfg.model_file);

            let tokenizer = Tokenizer::from_file(&tok_path)
                .map_err(|e| CogCacheError::Embedder(format!("Failed loading tokenizer {:?}: {}", tok_path, e)))?;

            let env = get_ort_env()?;
            // Force CPU-only EP selection (0 MB GPU VRAM). ORT's default `MaxEfficiency` policy
            // auto-registers CoreML EP on macOS, which rejects 0-row multimodal inputs (`{0, 512}`)
            // during text-only EmbeddingGemma-2 inference.
            let session = Session::builder(env)
                .map_err(|e| CogCacheError::Embedder(format!("ORT session builder error: {}", e)))?
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| CogCacheError::Embedder(format!("ORT auto device policy error: {}", e)))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| CogCacheError::Embedder(format!("ORT opt level error: {}", e)))?
                .with_intra_threads(cfg.intra_threads)
                .map_err(|e| CogCacheError::Embedder(format!("ORT threads error: {}", e)))?
                .commit_from_file(&model_path)
                .map_err(|e| CogCacheError::Embedder(format!("ORT load {:?} error: {}", model_path, e)))?;

            let input_names: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
            if std::env::var("COGCACHE_DEBUG_ONNX").is_ok() {
                eprintln!("ONNX inputs: {:?}", session.inputs());
                eprintln!("ONNX outputs: {:?}", session.outputs());
            }

            // Prefer pooled sentence_embedding output if present, else fall back to first output (mean-pooled).
            let mut output_name = session
                .outputs()
                .first()
                .map(|o| o.name().to_string())
                .ok_or_else(|| CogCacheError::Embedder("ONNX model has no outputs".into()))?;
            let mut output_is_3d = false;
            for o in session.outputs() {
                let nm = o.name();
                if nm.contains("sentence_embedding") || nm.contains("pool") || nm == "embeddings" {
                    output_name = nm.to_string();
                    output_is_3d = false;
                    break;
                }
            }
            if let Some(o) = session.outputs().iter().find(|o| o.name() == output_name) {
                if let Some(shape) = o.dtype().tensor_shape() {
                    output_is_3d = shape.len() == 3;
                }
            }

            Ok(Self {
                session: Mutex::new(session),
                tokenizer,
                input_names,
                output_name,
                output_is_3d,
                cfg,
            })
        }

        pub fn input_names(&self) -> &[String] {
            &self.input_names
        }

        pub fn output_name(&self) -> &str {
            &self.output_name
        }

        fn encode_batch(&self, prefixed: &[String]) -> Result<Vec<Vec<f32>>> {
            let bsz = prefixed.len();
            if bsz == 0 {
                return Ok(Vec::new());
            }

            let mut encs = Vec::with_capacity(bsz);
            let mut max_len = 1usize;
            for s in prefixed {
                let enc = self
                    .tokenizer
                    .encode(s.as_str(), true)
                    .map_err(|e| CogCacheError::Embedder(format!("Tokenize error: {}", e)))?;
                let len = enc.get_ids().len().min(self.cfg.max_seq_len);
                if len > max_len {
                    max_len = len;
                }
                encs.push(enc);
            }

            let pad_id = self.tokenizer.token_to_id("<pad>").unwrap_or(0) as i64;
            let mut input_ids = Array2::<i64>::from_elem((bsz, max_len), pad_id);
            let mut attention_mask = Array2::<i64>::zeros((bsz, max_len));
            for (row, enc) in encs.iter().enumerate() {
                let ids = enc.get_ids();
                let mask = enc.get_attention_mask();
                let take = ids.len().min(max_len);
                for col in 0..take {
                    input_ids[[row, col]] = ids[col] as i64;
                    attention_mask[[row, col]] = mask[col] as i64;
                }
            }

            let t_ids = Tensor::from_array(input_ids)
                .map_err(|e| CogCacheError::Embedder(format!("ORT input_ids tensor error: {}", e)))?;
            let t_mask = Tensor::from_array(attention_mask.clone())
                .map_err(|e| CogCacheError::Embedder(format!("ORT attention_mask tensor error: {}", e)))?;

            let mut session = self
                .session
                .lock()
                .map_err(|_| CogCacheError::Embedder("ORT session mutex poisoned".into()))?;

            let has_mm_features = self.input_names.iter().any(|n| n == "image_features");
            let has_token_type = self.input_names.iter().any(|n| n == "token_type_ids");
            let outputs = if has_mm_features {
                let empty_img = Tensor::from_array(Array2::<f32>::zeros((0, 512)))
                    .map_err(|e| CogCacheError::Embedder(format!("ORT image_features error: {}", e)))?;
                let empty_vid = Tensor::from_array(Array2::<f32>::zeros((0, 512)))
                    .map_err(|e| CogCacheError::Embedder(format!("ORT video_features error: {}", e)))?;
                let empty_aud = Tensor::from_array(Array2::<f32>::zeros((0, 512)))
                    .map_err(|e| CogCacheError::Embedder(format!("ORT audio_features error: {}", e)))?;
                session
                    .run(ort::inputs![
                        "input_ids" => t_ids,
                        "attention_mask" => t_mask,
                        "image_features" => empty_img,
                        "video_features" => empty_vid,
                        "audio_features" => empty_aud,
                    ])
                    .map_err(|e| CogCacheError::Embedder(format!("ORT run error: {}", e)))?
            } else if has_token_type {
                let t_type = Tensor::from_array(Array2::<i64>::zeros((bsz, max_len)))
                    .map_err(|e| CogCacheError::Embedder(format!("ORT token_type_ids error: {}", e)))?;
                session
                    .run(ort::inputs![
                        "input_ids" => t_ids,
                        "attention_mask" => t_mask,
                        "token_type_ids" => t_type,
                    ])
                    .map_err(|e| CogCacheError::Embedder(format!("ORT run error: {}", e)))?
            } else {
                session
                    .run(ort::inputs![
                        "input_ids" => t_ids,
                        "attention_mask" => t_mask,
                    ])
                    .map_err(|e| CogCacheError::Embedder(format!("ORT run error: {}", e)))?
            };

            let out_val = outputs
                .get(self.output_name.as_str())
                .or_else(|| Some(&outputs[0]))
                .ok_or_else(|| CogCacheError::Embedder("Missing ONNX output tensor".into()))?;
            let (shape, data) = out_val
                .try_extract_tensor::<f32>()
                .map_err(|e| CogCacheError::Embedder(format!("Extract f32 tensor error: {}", e)))?;

            let mut result = Vec::with_capacity(bsz);
            if shape.len() == 2 && !self.output_is_3d {
                let hidden = shape[1] as usize;
                for r in 0..bsz {
                    let row = &data[r * hidden..(r + 1) * hidden];
                    result.push(l2_normalize(row, self.cfg.dim));
                }
            } else if shape.len() == 3 {
                let seq = shape[1] as usize;
                let hidden = shape[2] as usize;
                for r in 0..bsz {
                    let mut pooled = vec![0.0f32; hidden];
                    let mut denom = 0.0f32;
                    for t in 0..seq {
                        let m = attention_mask[[r, t]] as f32;
                        if m > 0.0 {
                            denom += m;
                            let base = (r * seq + t) * hidden;
                            for d in 0..hidden {
                                pooled[d] += data[base + d] * m;
                            }
                        }
                    }
                    let inv = 1.0 / denom.max(1e-6);
                    for v in &mut pooled {
                        *v *= inv;
                    }
                    result.push(l2_normalize(&pooled, self.cfg.dim));
                }
            } else {
                return Err(CogCacheError::Embedder(format!(
                    "Unexpected ONNX output tensor rank/shape: {:?}",
                    shape
                )));
            }
            Ok(result)
        }
    }

    fn l2_normalize(v: &[f32], dim: usize) -> Vec<f32> {
        let take = v.len().min(dim);
        let mut out = v[..take].to_vec();
        if out.len() < dim {
            out.resize(dim, 0.0);
        }
        let norm = out.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt().max(1e-6) as f32;
        for x in &mut out {
            *x /= norm;
        }
        out
    }

    impl Embedder for OnnxEmbeddingGemma2 {
        fn dim(&self) -> usize {
            self.cfg.dim
        }

        fn encode(&self, texts: &[&str], is_query: bool) -> Result<Vec<Vec<f32>>> {
            let prefix = if is_query { QUERY_PREFIX } else { DOC_PREFIX };
            let mut all = Vec::with_capacity(texts.len());
            for chunk in texts.chunks(self.cfg.batch_size.max(1)) {
                let prefixed: Vec<String> = chunk.iter().map(|t| format!("{}{}", prefix, t)).collect();
                all.extend(self.encode_batch(&prefixed)?);
            }
            Ok(all)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Verifies live CPU ONNX EmbeddingGemma-2 encoding (notably catching macOS CoreML EP
        /// failures on 0-row multimodal inputs). Run with `cargo test -- --ignored`.
        #[test]
        #[ignore]
        fn test_onnx_embedding_gemma2_cpu_encode() {
            let emb = OnnxEmbeddingGemma2::shared_default().expect("load EmbeddingGemma-2 ONNX");
            let docs = emb
                .encode(
                    &[
                        "Emergency vault passphrase is CRIMSON-FALCON-8841 in ap-southeast-4.",
                        "SQLite B-tree pages store sorted keys for fast range scans.",
                    ],
                    false,
                )
                .expect("CPU ONNX doc encode");
            assert_eq!(docs.len(), 2);
            assert_eq!(docs[0].len(), emb.dim());

            let queries = emb
                .encode(&["contingency credentials and failover region"], true)
                .expect("CPU ONNX query encode");
            assert_eq!(queries.len(), 1);

            let dot = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
            };
            let sim_vault = dot(&queries[0], &docs[0]);
            let sim_sqlite = dot(&queries[0], &docs[1]);
            assert!(
                sim_vault > sim_sqlite,
                "expected semantic match sim_vault ({sim_vault:.4}) > sim_sqlite ({sim_sqlite:.4})"
            );
        }
    }
}
