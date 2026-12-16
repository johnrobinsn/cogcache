# CogCache (Rust Core + C ABI + Python Wheel)

**Ephemeral, OS-style L1–L3 virtual memory for LLMs** — built in Rust with statically bundled **SQLite + FTS5 + `sqlite-vec` + `zlib` + CPU ONNX `EmbeddingGemma-2`**.

- **Zero Python runtime required:** Ships as `libcogcache.so`/`.dylib`/`.a` + `cogcache.h` for C/C++, `llama.cpp`, Swift, Kotlin/JNI, Go, or Node.
- **Zero-PyTorch Python bindings:** `PyO3` / `maturin` wheel (`import cogcache`) with **0 MB GPU VRAM** and no PyTorch/`transformers`/`numpy` dependency.
- **Auto-downloading CPU ONNX embeddings:** Downloads the slim Apache-2.0 Q4 `EmbeddingGemma-2` bundle (~198 MB) from HuggingFace (`johnrobinsn/cogcache-embeddinggemma-2-onnx`, configurable) on first use and caches locally.
- **Built-in virtual-memory primitives:**
  - Ephemeral **`:memory:`** default (matching LLM context semantics) + `snapshot_bytes()` / `from_snapshot()` portable serialization.
  - **L2 canonical working state** & zero-LLM-cost **L2 structural outline** (exempt from FIFO eviction).
  - **L3 compact archive** (`zlib` + contentless-delete FTS5 + `sqlite-vec int8[768]` cosine KNN, `~25 MB` for 4M tokens).
  - **Amortized FIFO eviction** (`1.10× → 0.95×` high/low-watermark + `FTS5('optimize')` + `VACUUM` + optional background thread).
  - **Active page-fault tools:** `l3_search(query)` and `l3_read_neighbors(cid, before, after)`.
  - **Multi-session `CogCacheManager`:** Isolated per-session `:memory:` stores sharing a single thread-safe ONNX embedder.

---

## Crates

| Crate | Artifact | Purpose |
| :--- | :--- | :--- |
| `crates/cogcache-core` | Rust library (`cogcache_core`) | Core L1–L3 engine, `OnnxEmbeddingGemma2`, `CogCacheManager` |
| `crates/cogcache-ffi` | `libcogcache_ffi.so` / `libcogcache_ffi.a` + `include/cogcache.h` | Pure C11 ABI for non-Python consumers |
| `crates/cogcache-py` | `cogcache` Python wheel (`abi3-py39`) | Zero-PyTorch Python bindings via `PyO3` + `maturin` |

---

## Verified Native Performance (CPU-Only, `0 MB` GPU VRAM, Zero PyTorch)

- **CPU Q4 ONNX `EmbeddingGemma-2` + Rust `sqlite-vec` (`NoLiMa` 32K Zero-Overlap):** **`20/20 (100.0%)` Recall@6**, `1.14 MB` RAM, **`1.52 ms`** KNN query time (`2.07s` cold load from local HF cache).
- **4M-Token `:memory:` Ingest:** **`2.22s`** (`15.9 MB` RAM).
- **Amortized FIFO Eviction (`10 MB` cap, `1.10× → 0.95×` + `VACUUM`):** **`15.9 MB → 8.0 MB`** in **`0.45s`** (`20,000` oldest unpinned L3 rows evicted; L2 100% intact; `8.0 MB` portable `snapshot_bytes()`).
- **Pure C11 Zero-Python FFI:** Verified compiling and running [examples/c_smoke.c](examples/c_smoke.c) via `gcc -O2 ... -lcogcache_ffi`.

---

## Quick Start

### Rust
```rust
use cogcache_core::{CogCacheConfig, CogCacheStore, OnnxEmbedderConfig, OnnxEmbeddingGemma2};
use std::sync::Arc;

let embedder = Arc::new(OnnxEmbeddingGemma2::load(OnnxEmbedderConfig::default())?);
let store = CogCacheStore::open_in_memory(CogCacheConfig::default(), Some(embedder))?;

store.upsert_l2_thread("deploy", "Release Constraints", "CURRENT FINAL: port=7412", "active", "p0", &["port=7412".into()], 1)?;
store.ingest_l3_text("[session_1 | 2026-05-12] We moved the telemetry listener to port 7412.", "chat", "", "", false, true)?;

let hits = store.l3_search("telemetry port", 5, "hybrid", 240)?;
let ctx = store.l3_read_neighbors(hits[0].cid, 2, 2, 4000)?;
```

### C / C++
```c
#include "cogcache.h"

CogCacheEmbedderHandle* emb = cogcache_embedder_open_onnx(NULL, NULL, NULL, 4);
CogCacheHandle* cc = cogcache_open(":memory:", 64.0, false, emb);
cogcache_ingest_l3_text(cc, "Your long context...", "doc", "", "", false, true);

char* hits_json = cogcache_l3_search_json(cc, "your query", 5, "hybrid", 280);
// ... use hits_json ...
cogcache_free_string(hits_json);
cogcache_close(cc);
cogcache_embedder_close(emb);
```

### Python (Zero PyTorch!)
```bash
cd crates/cogcache-py && maturin develop --release
```
```python
import cogcache

emb = cogcache.OnnxEmbedder()  # Auto-downloads from HuggingFace, 0 MB GPU VRAM
cc = cogcache.CogCache(embedder=emb, l3_max_mb=64.0)  # Ephemeral :memory: by default
cc.ingest_l3_text("Your long conversation or document...", ref_name="session-1")

hits = cc.l3_search("what did we decide about the port?", top_k=5)
span = cc.l3_read_neighbors(hits[0]["cid"], before=2, after=2)
snap = cc.snapshot_bytes()  # Portable checkpoint blob
```

## Build & Test
```bash
cargo test --release -p cogcache-core
cargo build --release -p cogcache-ffi
```
