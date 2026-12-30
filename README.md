# CogCache (Rust Core + C ABI + Python Wheel)

**Ephemeral, OS-style virtual memory for LLMs** — built in Rust with statically bundled **SQLite + FTS5 + `sqlite-vec` + `zlib` + CPU ONNX `EmbeddingGemma-2`**.

- **Zero Python runtime required:** Ships as `libcogcache_ffi.so`/`.dylib`/`.a` + `cogcache.h` for C/C++, `llama.cpp`, Swift, Kotlin/JNI, Go, or Node.
- **Zero-PyTorch Python bindings:** `PyO3` / `maturin` wheel (`import cogcache`) with **0 MB GPU VRAM** and no PyTorch/`transformers`/`numpy` dependency.
- **Zero-config CPU ONNX embeddings (`embedder="auto"`):** Automatically downloads and shares a single process-wide Apache-2.0 Q4 `EmbeddingGemma-2` bundle (~198 MB) from HuggingFace (`johnrobinsn/cogcache-embeddinggemma-2-onnx`, configurable) on first use. Pass `embedder=None` for zero-download BM25-only mode.
- **Built-in virtual-memory primitives:**
  - Ephemeral **`:memory:`** default (matching LLM context semantics) + `snapshot()` / `from_snapshot()` portable serialization.
  - **Working notes** (`set_note`, `get_note`, `search_notes`, `render_notes`, `build_outline_note`) — mutable, keyed state exempt from FIFO eviction.
  - **Compact paged archive** (`zlib` + contentless-delete FTS5 + `sqlite-vec int8[768]` cosine KNN, `~25 MB` for 4M tokens) with automatic content-hash deduplication.
  - **Automatic amortized FIFO eviction** (`1.10× → 0.95×` high/low-watermark + `FTS5('optimize')` + `VACUUM` + optional background thread).
  - **Unified `search()` + `expand()`:** Single-chunk hits (`window=0`) for active tool-calling models, or expanded/merged spans (`window>0`, `max_chars`, `best_last`, `multihop`) for passive pre-retrieval.
  - **Built-in LLM `ToolKit` (`cc.toolkit(...)`):** Framework-agnostic tool schemas (`"openai"`, `"anthropic"`, `"mcp"`), compact `system_prompt()`, and guarded `call(name, args)` dispatch (inline `[cid=X/N | already shown]` dedup, auto-expand top unseen hit, `cid` bounds self-correction, L1 char clamping).
  - **Multi-session `CogCacheManager`:** Isolated per-session `:memory:` stores sharing a single thread-safe ONNX embedder.

---

## Crates

| Crate | Artifact | Purpose |
| :--- | :--- | :--- |
| `crates/cogcache-core` | Rust library (`cogcache_core`) | Core virtual-memory engine, `OnnxEmbeddingGemma2`, `CogCacheManager` |
| `crates/cogcache-ffi` | `libcogcache_ffi.so` / `libcogcache_ffi.a` + `include/cogcache.h` | Pure C11 ABI for non-Python consumers |
| `crates/cogcache-py` | `cogcache` Python wheel (`abi3-py39`) | Zero-PyTorch Python bindings via `PyO3` + `maturin` |

---

## Verified Native Performance (CPU-Only, `0 MB` GPU VRAM, Zero PyTorch)

- **CPU Q4 ONNX `EmbeddingGemma-2` + Rust `sqlite-vec` (`NoLiMa` 32K Zero-Overlap):** **`20/20 (100.0%)` Recall@6**, `1.14 MB` RAM, **`1.52 ms`** KNN query time (`2.07s` cold load from local HF cache).
- **4M-Token `:memory:` Ingest:** **`2.22s`** (`15.9 MB` RAM).
- **Amortized FIFO Eviction (`10 MB` cap, `1.10× → 0.95×` + `VACUUM`):** **`15.9 MB → 8.0 MB`** in **`0.45s`** (`20,000` oldest unpinned chunks evicted; working notes 100% intact; `8.0 MB` portable `snapshot()`).
- **Pure C11 Zero-Python FFI:** Verified compiling and running [examples/c_smoke.c](examples/c_smoke.c) via `gcc -O2 ... -lcogcache_ffi`.

---

## Quick Start (`v0.4`)

### Python (Zero PyTorch!)
```bash
cd crates/cogcache-py && maturin develop --release
```
```python
import cogcache

# Ephemeral :memory: store; auto-loads & shares CPU ONNX embedder (0 MB GPU VRAM)
cc = cogcache.CogCache(max_mb=64.0)

cc.ingest("[session_1 | 2026-05-12] We moved the telemetry listener to port 7412.", source="chat")
cc.set_note("deploy", "Release Constraints", "CURRENT FINAL: port=7412", constraints=["port=7412"], priority="p0")

# Active tool-calling style (single-chunk pointers + surgical expansion)
hits = cc.search("what did we decide about the port?", top_k=5)
span = cc.expand(hits[0]["cid"], before=2, after=2)

# Or passive pre-retrieval (expanded & merged spans ready for prompt injection)
context_spans = cc.search("telemetry port", top_k=6, window=1, max_chars=4000, best_last=True)

# Compact Markdown block of active working notes + portable checkpoint blob
notes_md = cc.render_notes()
snap = cc.snapshot()

# Ready-to-wire LLM tool calling (OpenAI / vLLM / llama-server / Anthropic / MCP)
tk = cc.toolkit(include_notes=True)          # default tool_prefix="memory_" -> memory_search, memory_expand, ...
tools = tk.schemas("openai")                 # or "anthropic" / "mcp"
sys_block = tk.system_prompt()               # tool guide + valid cid range + active notes + outline
tool_out = tk.call("memory_search", {"query": "telemetry port"})
```

### Rust
```rust
use cogcache_core::{CogCacheConfig, CogCacheStore, IngestOptions, NoteOptions, SearchOptions};

let store = CogCacheStore::open_default(None, CogCacheConfig::default())?;

let constraints = vec!["port=7412".to_string()];
store.set_note(
    "deploy",
    "Release Constraints",
    "CURRENT FINAL: port=7412",
    NoteOptions { constraints: &constraints, priority: "p0", ..Default::default() },
)?;
store.ingest(
    "[session_1 | 2026-05-12] We moved the telemetry listener to port 7412.",
    IngestOptions { source: "chat", ..Default::default() },
)?;

let hits = store.search("telemetry port", SearchOptions { top_k: 5, ..Default::default() })?;
let ctx = store.expand(hits[0].cid, 2, 2, 4000)?;
```

### C / C++
```c
#include "cogcache.h"

CogCacheEmbedderHandle* emb = cogcache_embedder_default();
CogCacheHandle* cc = cogcache_open(":memory:", 64.0, 0.0, false, emb);
cogcache_ingest(cc, "Your long context...", "doc", "", false, true, "");

char* hits_json = cogcache_search_json(cc, "your query", 5, NULL, 0, 0, -1.0, "hybrid", false, false, 280);
// ... use hits_json ...
cogcache_free_string(hits_json);
cogcache_close(cc);
cogcache_embedder_close(emb);
```

---

## Python API Overview (`v0.4`)

| Category | Signature | Purpose |
| :--- | :--- | :--- |
| **Lifecycle** | `CogCache(max_mb=64.0, recency_weight=0.0, chunk_chars=380, chunk_overlap_chars=40, dedup_chunks=True, enable_bg_eviction=False, high_watermark=1.10, low_watermark=0.95, db_path=None, wal_checkpoint_every=64, dense_dim=768, embedder="auto")` | Open ephemeral `:memory:` (or disk-backed) store; `embedder="auto"` shares one CPU ONNX model process-wide (`None` for BM25-only) |
| | `CogCache.from_snapshot(snapshot, max_mb=64.0, recency_weight=0.0, embedder="auto")` | Restore `:memory:` store from `snapshot()` bytes |
| | `CogCacheManager(max_sessions=64, max_mb=64.0, recency_weight=0.0, ..., embedder="auto")` | Multi-session LRU store factory sharing one embedder (`get_or_create`, `restore_session`, `remove`, `list_sessions`) |
| **Ingest** | `ingest(text, source="stream", header="", pinned=False, embed=True, thread_id="") -> int` | Chunk, deduplicate, compress, and index text (auto-enforces FIFO cap) |
| | `ingest_chunks(chunks, source="stream", pinned=False, embed=True, thread_id="") -> int` | Batch-ingest pre-chunked `(text, seq_pos)` pairs |
| **Retrieve** | `search(query, top_k=6, source_prefix=None, window=0, max_chars=None, recency_weight=None, mode="hybrid", best_last=False, multihop=False, snippet_chars=280) -> list[dict]` | Unified hybrid RRF search (`window=0` pointers or `window>0` merged spans) |
| | `expand(cid, before=2, after=2, max_chars=6000) -> dict` | `O(log N)` contiguous read around chunk `cid` |
| **Working Notes** | `set_note(key, title, body, constraints=None, priority="p1", status="active", updated_seq=0)` | Upsert a canonical working note (exempt from FIFO eviction) |
| | `get_note(key) -> dict \| None` | Exact lookup by key |
| | `search_notes(query="", active_only=False, limit=None) -> list[dict]` | BM25 search across notes, or list all matching notes when `query=""` |
| | `set_note_status(key, status) -> bool` / `delete_note(key) -> bool` | Lifecycle status (`"active"`, `"pinned"`, `"archived"`, `"superseded"`) or deletion |
| | `render_notes(active_only=True, max_items=16) -> str` | Compact Markdown summary for prompt injection (`max_items=None` for unlimited) |
| | `build_outline_note(key="outline", title="Memory Outline", max_entries=32) -> str` | Zero-LLM-cost structural skeleton saved as a pinned note |
| **LLM ToolKit** | `cc.toolkit(include_notes=False, auto_expand_top=1, max_tool_chars=4000, tool_prefix="memory_", ...)` | Returns a `ToolKit` with `schemas("openai"\|"anthropic"\|"mcp")`, `tool_names()`, `handles_tool(name)`, `system_prompt()`, `call(name, args)`, `next_turn()`, `reset_seen()`, `stats()` |
| **Maintenance** | `snapshot() -> bytes`, `stats() -> dict`, `evict_if_needed(batch_rows=4000)`, `checkpoint_wal()`, `set_max_mb(max_mb)`, `used_bytes()`, `disk_bytes()` | Serialization, telemetry, manual eviction/WAL control |

---

## Examples & Model Performance

See **[examples/README.md](examples/README.md)** for full setup guides, `vLLM` launch flags, and complete benchmarks:
- **[examples/vllm_agent.py](examples/vllm_agent.py)** — Minimal zero-PyTorch Python agent wiring Rust `cogcache` to any OpenAI-compatible tool-calling LLM (`google/gemma-4-E4B-it`, `Qwen/Qwen3.5-4B`, etc.).
- **[examples/benchmark_4m.py](examples/benchmark_4m.py)** — Runnable **`32K → 115K → 512K → 1M → 4M`** scaling demo comparing Full KV vs. Rust `CogCache` live (plus `--no-llm` CPU-only mode).
- **[examples/c_smoke.c](examples/c_smoke.c)** — Pure C11 zero-Python example using `cogcache.h` + `libcogcache_ffi`.

> **Tool-calling caveat:** Active page-fault tools (`search` + `expand`) require a model with reliable native function calling (e.g., `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-4B`, `CogCore-Qwen3.5-4B-v91`, or larger models). Small/weak tool callers (e.g., `2B` models) can over-search or hallucinate chunk IDs; for those models, use passive `store.search(query, window=1, max_chars=..., best_last=True)` pre-retrieval instead.

### Scaling from `32K` to `4M` Tokens (`google/gemma-4-E4B-it`, Live via [examples/benchmark_4m.py](examples/benchmark_4m.py))

| Scale | Tokens | Full KV (`128K` cap) | **Rust `CogCache`** Acc | **Rust `CogCache`** KV VRAM | Query Time (6 Qs) | `:memory:` RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32K`** | `32,748` | `83.3%` (`562 MB`, `10.7s`) | **`100.0%` (`6/6`)** | **`49.9 MB`** (`11×` less) | **`6.3s`** | `0.96 MB` |
| **`115K`** | `114,973` | `100.0%` (`1,909 MB`, `42.6s`) | **`100.0%` (`6/6`)** | **`50.5 MB`** (`38×` less) | **`7.8s`** (`5.5×` faster) | `1.13 MB` |
| **`512K`** | `~524K` | *Exceeds `128K` (~`8.4 GB` KV)* | **`100.0%` (`6/6`)** | **`50.2 MB`** | **`7.6s`** | `1.93 MB` |
| **`1M`** | `~1.05M` | *Exceeds `128K` (~`16.8 GB` KV)* | **`100.0%` (`6/6`)** | **`49.9 MB`** | **`7.0s`** | `2.93 MB` |
| **`4M`** | **`~4.19M`** | *Exceeds `128K` (~`67.1 GB` KV)* | **`100.0%` (`6/6`)** | **`50.1 MB`** (`1,340×` less) | **`6.8s`** | **`8.86 MB`** |

### Standard Long-Context Benchmarks: `google/gemma-4-E4B-it` (`128K` Full KV vs. Rust `CogCache`)

Measured end-to-end with [examples/vllm_agent.py](examples/vllm_agent.py) + CPU Q4 ONNX `EmbeddingGemma-2` (`0 MB` embedder VRAM, zero PyTorch):

| Benchmark | Context | `Gemma 4 E4B` Full KV (`128K`) | `Gemma 4 E4B` **Rust `CogCache`** | Full KV VRAM | `CogCache` KV VRAM | KV Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NoLiMa Zero-Overlap `32K`** | `21K` tok | `80.0%` | **`85.0%`** (`100%` Rec@6) | `367.9 MB` | **`35.8 MB`** | **`10.3×`** |
| **NoLiMa Zero-Overlap `100K`** | `64K` tok | `90.0%` | **`90.0%`** (`100%` Rec@6) | `1,066.3 MB` | **`35.0 MB`** | **`30.5×`** |
| **LoCoMo-MC10** (`n=100`, Tool-Cold) | `~25K` tok | **`71.0%`** | **`69.0%`** (`adv=85% vs 60%`) | `399.5 MB` | **`86.9 MB`** | **`4.6×`** |
| **MemoryAgentBench `CR-SH 64K`** (Tools) | `78K` tok | `64.0%` | **`88.0%`** (`+24 pts`) | `1,304.4 MB` | **`41.9 MB`** | **`31.1×`** |
| **MemoryAgentBench `TTL-Bank77 100K`** | `120K` tok | `88.0%` | **`96.0%`** (`+8 pts`) | `1,981.2 MB` | **`22.3 MB`** | **`88.8×`** |
| **`LongCodeQA` (`32K–128K` real repos, `n=75`)** | `27K–100K` | `49.3%` | **`65.3%`** (`+16.0 pts`; **`76.0%` @ `1M`**) | `1,041.3 MB` | **`91.9 MB`** | **`11.3×`** (`135×` @ `1M`) |
| **`RepoQA` (6-lang code search, `n=30`)** | `25K–95K` | `73.3%` fn | **`90.0%` fn** (`96.7%` file; `83.3%` file `>128K`) | `883.2 MB` | **`82.0 MB`** | **`10.8×`** |
| **7-Suite Macro Mean (`<=128K` head-to-head)** | `21K–120K` | **`73.7%`** | **`83.3%` (`+9.6`)** | **`1,006.3 MB`** | **`56.5 MB`** | **`17.8×` avg** |

---

## Build & Test
```bash
cargo test --workspace
cargo build --release -p cogcache-ffi
```
