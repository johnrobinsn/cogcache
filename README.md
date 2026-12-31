<p align="center">
  <img src="assets/header.jpg" alt="CogCache — OS-style virtual memory for LLMs" width="100%">
</p>

# CogCache

**Running out of VRAM every time you push a local LLM past 32K context?**

KV cache devours gigabytes of GPU memory, attention turns blurry long before you hit OOM, and the moment a long session or codebase crosses `max_model_len`, your model hits a hard wall.

**CogCache gives local and agentic LLMs tens of millions of tokens of external virtual memory — for `0 MB` of extra GPU VRAM.**

Treat the context window like **L1 cache**, and let CogCache manage everything else in compressed, searchable host RAM or on disk:
- **Millions of tokens in megabytes of RAM:** `4M` searchable tokens fits in **`~9–25 MB`** of host RAM. Give CogCache a `64–256 MB` budget and you can hold **tens of millions of tokens** in memory — or point `db_path` at disk to scale even further — while GPU KV cache stays flat at **`~35–110 MB`**.
- **Sharper *and* faster than stuffing Full KV:** On `google/gemma-4-E4B-it`, CogCache beats native `128K` Full KV by **`+9.6` points** across 7 benchmarks (`83.3%` vs. `73.7%`) while cutting KV-cache VRAM by **`18×` on average** (and **`1,340×`** at `4M` tokens).
- **Zero-bloat native Rust engine:** Statically bundles **SQLite + FTS5 + `sqlite-vec` + `zlib` + CPU Q4 ONNX `EmbeddingGemma-2`**. Ships as a **Rust library**, a **pure C11 ABI** (`libcogcache_ffi` + `cogcache.h`, zero Python runtime), and a **zero-PyTorch Python wheel** (`import cogcache`).

---

## Why CogCache?

Every few months a new LLM advertises a larger context window — 128K, 256K, 1M+ tokens. In practice, **a giant context window is not a memory system**; it is an expensive, linearly growing, increasingly blurry RAM buffer:

1. **KV-cache VRAM grows linearly — and fast** (while full-attention prefill scales quadratically): On a heavily KV-shared model like `google/gemma-4-E4B-it` (`16 KiB/tok` BF16), `4M` tokens would require `~67 GB` of KV cache; on standard full-attention 4B–8B GQA models like `Llama-3.1-8B` or `Qwen3-4B/8B` (`128–144 KiB/tok`), `4M` tokens takes **`~550–620 GB`** per session.
2. **Reasoning degrades well before VRAM runs out:** Stuffing 64K–256K tokens directly into attention dilutes focus and triggers thinking loops — even strong native `128K` models drop `10–24` points on superseded facts and multi-file repositories.
3. **Hard context ceilings are brittle:** Once a conversation or codebase crosses a model's `max_model_len`, native Full KV fails completely.

### The Cognitive Core Thesis

Instead of cramming every past turn, tool output, and repository file into bloated weights or an oversized KV cache, keep the LLM focused on what it does best — **fast reasoning and disciplined tool use** (a lean *cognitive core*) — and pair it with a dedicated, flexible **external memory system**.

- **Why text-level virtual memory beats KV compression:** Paging exact text spans back into a bounded L1 prompt lets *every layer* of the transformer re-attend natively with zero model surgery, while compressed text is **`1,000×–7,000×` smaller** than BF16 KV tensors.
- **Why embedded Rust instead of a RAG service:** No vector database daemon, no PyTorch, no GPU contention — just one self-contained library you can embed in a local coding agent, a `vLLM` / `llama.cpp` runtime, a mobile app, or a multi-session server.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Active Context Window (L1 — Bounded GPU KV Cache, e.g. 4K–32K tokens)       │
│    • Recent conversation turns + system instructions                         │
│    • Compact Working Notes summary (`render_notes()`) + structural outline   │
│    • Paged spans pulled in on demand via `ToolKit` or passive `search()`     │
├──────────────────────────────────────────────────────────────────────────────┤
│  Working Notes (Mutable, Keyed, Exempt from FIFO Eviction)                   │
│    • Canonical decisions, constraints, status (`active|pinned|superseded`)   │
│    • Zero-LLM-cost outline note (Session Timeline or Codebase Repo Map)      │
├──────────────────────────────────────────────────────────────────────────────┤
│  Paged Archive (Ephemeral `:memory:` or Disk SQLite, FIFO-Capped)            │
│    • `zlib`-compressed chunks with monotonic sequential `cid` (1, 2, 3, …)   │
│    • Normalized 128-bit content-hash deduplication before embedding          │
│    • Contentless-delete FTS5 BM25 (exact symbols, IDs, ports, stack traces)  │
│    • `sqlite-vec` int8[768] cosine KNN via CPU Q4 ONNX `EmbeddingGemma-2`    │
└──────────────────────────────────────────────────────────────────────────────┘
          ▲                                              ▲
          │ Active tool-calling models (`>= 4B`)         │ Small / non-tool models
          │ `cc.toolkit()` -> `memory_search`,           │ Passive pre-retrieval:
          │ `memory_expand`, optional note tools         │ `cc.search(q, window=1, best_last=True)`
```

### Two Retrieval Modes: Active vs. Passive

1. **Active Page-Fault Mode (`ToolKit` — recommended for `>= 4B` tool-calling models):**
   - **No pre-search before generation.** On each turn, inject only `tk.system_prompt()` (tool guide + active working notes + structural outline, ~350–650 tokens) alongside recent L1 turns and pass `tk.schemas("openai")` to your LLM.
   - If L1 or working notes already contain the answer, the model responds immediately with zero retrieval calls. When it needs evicted context, it triggers a page fault (`memory_search` / `memory_expand`), letting it formulate targeted queries and run multi-hop lookups without stuffing unrequested chunks into L1.
   - See [examples/vllm_agent.py](examples/vllm_agent.py) for a complete runnable `vLLM` / OpenAI-compatible loop, [examples/benchmark_4m.py](examples/benchmark_4m.py) for the `32K → 4M` multi-hop benchmark, and [examples/c_smoke.c](examples/c_smoke.c) for pure C11 usage.
2. **Passive Pre-Retrieval Mode (fallback for `< 4B` or non-tool-calling models):**
   - Before calling generate, run `cc.search(user_msg, top_k=6, window=1, max_chars=4000, best_last=True)` and inject the returned merged spans directly into the L1 prompt — zero tool calls required.
   - See [examples/README.md](examples/README.md) for setup guides, `vLLM` flags, and mode trade-offs.

---

## Core Features

- **Flexible storage lifecycles:**
  - **Ephemeral `:memory:` by default** (matching LLM session semantics, zero stale disk leaks) + **`CogCacheManager`** for multi-session LRU isolation sharing one thread-safe embedder.
  - **Disk-backed SQLite** (`db_path=...`) with automatic WAL checkpointing for persistent agents.
  - **Portable checkpoints** (`snapshot()` / `from_snapshot()`) serializing the entire store into a single byte blob via `sqlite3_serialize()`.
- **Zero-config CPU ONNX embeddings (`embedder="auto"`):** Automatically downloads and shares one process-wide Apache-2.0 Q4 `EmbeddingGemma-2` bundle (~198 MB, `0 MB` GPU VRAM) from HuggingFace (`johnrobinsn/cogcache-embeddinggemma-2-onnx`, configurable). Pass `embedder=None` for zero-download BM25-only mode.
- **Unified hybrid retrieval (`search()` + `expand()`):** Reciprocal Rank Fusion over FTS5 BM25 + int8 cosine KNN, with optional `recency_weight`, `source_prefix` scoping, `multihop` identifier following, `best_last` prompt ordering, and `O(log N)` contiguous `expand(cid, before, after)`.
- **Working notes (`set_note` / `get_note` / `search_notes` / `render_notes` / `build_outline_note`):** Mutable, eviction-exempt state for tracking canonical decisions and superseding stale facts without bloating the prompt.
- **Automatic amortized FIFO eviction:** Enforces `max_mb` automatically on ingest (`1.10× → 0.95×` high/low watermark + `FTS5('optimize')` + `VACUUM`, plus optional background thread) while preserving pinned chunks and working notes.
- **Built-in LLM `ToolKit` (`cc.toolkit(...)`):** Framework-agnostic schemas (`"openai"`, `"anthropic"`, `"mcp"`), compact `system_prompt()`, configurable `tool_prefix` (default `"memory_"` to avoid collisions with `grep`/`web_search`), and guarded `call(name, args)` dispatch across Rust, Python, and C11.
- **Zero external runtime dependencies:** Pure C11 ABI (`libcogcache_ffi.so`/`.dylib`/`.a` + `cogcache.h`) for C/C++, `llama.cpp`, Swift, Kotlin/JNI, Go, or Node; zero-PyTorch `PyO3` wheel (`abi3-py39`) for Python.

---

## Quick Start (`v0.4`)

### Python (Zero PyTorch)
```bash
cd crates/cogcache-py && maturin develop --release
```
```python
import cogcache

# Ephemeral :memory: store; auto-loads & shares CPU ONNX embedder (0 MB GPU VRAM)
cc = cogcache.CogCache(max_mb=64.0)

cc.ingest("[session_1 | 2026-05-12] We moved the telemetry listener to port 7412.", source="chat")
cc.set_note("deploy", "Release Constraints", "CURRENT FINAL: port=7412", constraints=["port=7412"], priority="p0")

# Direct API: single-chunk pointers + surgical expansion
hits = cc.search("what did we decide about the port?", top_k=5)
span = cc.expand(hits[0]["cid"], before=2, after=2)

# Or passive pre-retrieval (expanded & merged spans ready for prompt injection)
context_spans = cc.search("telemetry port", top_k=6, window=1, max_chars=4000, best_last=True)

# Compact Markdown summary of active notes + portable checkpoint blob
notes_md = cc.render_notes()
snap = cc.snapshot()

# Ready-to-wire LLM ToolKit (OpenAI / vLLM / llama-server / Anthropic / MCP)
tk = cc.toolkit(include_notes=True)          # default tool_prefix="memory_" -> memory_search, memory_expand, ...
tools = tk.schemas("openai")                 # or "anthropic" / "mcp"
sys_block = tk.system_prompt()               # tool guide + valid cid range + active notes + outline
tool_out = tk.call("memory_search", {"query": "telemetry port"})
```

### Rust
```rust
use cogcache_core::{
    CogCacheConfig, CogCacheStore, CogCacheToolKit, IngestOptions, NoteOptions, SearchOptions,
    ToolKitConfig,
};
use std::sync::Arc;

let store = Arc::new(CogCacheStore::open_default(None, CogCacheConfig::default())?);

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

// Or expose directly to an LLM tool loop:
let tk = CogCacheToolKit::new(Arc::clone(&store), ToolKitConfig::default());
let schemas_json = tk.schemas_json("openai")?;
let tool_out = tk.call("memory_search", r#"{"query":"telemetry port"}"#)?;
```

### C / C++
```c
#include "cogcache.h"

CogCacheEmbedderHandle* emb = cogcache_embedder_default();
CogCacheHandle* cc = cogcache_open(":memory:", 64.0, 0.0, false, emb);
cogcache_ingest(cc, "Your long context...", "doc", "", false, true, "");

CogCacheToolKitHandle* tk = cogcache_toolkit_new(cc, true, 1, 4000);
char* schemas = cogcache_toolkit_schemas_json(tk, "openai");
char* out = cogcache_toolkit_call(tk, "memory_search", "{\"query\":\"your query\",\"top_k\":5}");

cogcache_free_string(out);
cogcache_free_string(schemas);
cogcache_toolkit_close(tk);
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

## Verified Performance & Benchmarks

### Native Engine (CPU-Only, `0 MB` GPU VRAM, Zero PyTorch)
- **Zero-overlap semantic recall (`NoLiMa 32K`):** **`20/20 (100.0%)` Recall@6**, `1.14 MB` RAM, **`1.52 ms`** KNN query time (`2.07s` cold load from local HF cache).
- **4M-token `:memory:` ingest:** **`2.22s`** (`15.9 MB` RAM).
- **Amortized FIFO eviction (`10 MB` cap, `1.10× → 0.95×` + `VACUUM`):** **`15.9 MB → 8.0 MB`** in **`0.45s`** (`20,000` oldest unpinned chunks evicted; working notes 100% intact).

### Scaling from `32K` to `4M` Tokens (`google/gemma-4-E4B-it`, Live via [examples/benchmark_4m.py](examples/benchmark_4m.py))

| Scale | Tokens | Full KV (`128K` cap) | **Rust `CogCache`** Acc | **Rust `CogCache`** KV VRAM | Query Time (6 Qs) | `:memory:` RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32K`** | `32,748` | `83.3%` (`562 MB`, `10.7s`) | **`100.0%` (`6/6`)** | **`49.9 MB`** (`11×` less) | **`6.3s`** | `0.96 MB` |
| **`115K`** | `114,973` | `100.0%` (`1,909 MB`, `42.6s`) | **`100.0%` (`6/6`)** | **`50.5 MB`** (`38×` less) | **`7.8s`** (`5.5×` faster) | `1.13 MB` |
| **`512K`** | `~524K` | *Exceeds `128K` (~`8.4 GB` KV)* | **`100.0%` (`6/6`)** | **`50.2 MB`** | **`7.6s`** | `1.93 MB` |
| **`1M`** | `~1.05M` | *Exceeds `128K` (~`16.8 GB` KV)* | **`100.0%` (`6/6`)** | **`49.9 MB`** | **`7.0s`** | `2.93 MB` |
| **`4M`** | **`~4.19M`** | *Exceeds `128K` (~`67.1 GB` KV)* | **`100.0%` (`6/6`)** | **`50.1 MB`** (`1,340×` less) | **`6.8s`** | **`8.86 MB`** |

### Standard Long-Context & Codebase Benchmarks: `google/gemma-4-E4B-it` (`128K` Full KV vs. Rust `CogCache`)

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

On models trained specifically for disciplined tool use and concise reasoning — such as **[`johnrobinsn/CogCore-Qwen3.5-4B`](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B)** (also available in [FP8](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B-FP8) and [GGUF](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B-GGUF)) — `CogCache` reaches **`79.2%`** on `MemoryAgentBench` (`96%` on superseded facts, vs. `40.0%` Full KV / `4.8%` stock `Qwen3.5-4B`), **`95.0%`** on `NoLiMa 128K`, and **`100.0%`** on `E3-Long 4M` at `21×–61×` less KV VRAM. See **[examples/README.md](examples/README.md)** for full tables and launch commands.

---

## Design Notes & Trade-Offs

- **Tool-calling model quality bar:** Active page-fault tools (`memory_search` + `memory_expand`) shine on models with reliable native function calling (`>= 4B` such as `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-4B`, [`johnrobinsn/CogCore-Qwen3.5-4B`](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B), or larger/frontier models). Small or weak tool callers (e.g., `2B` models) can over-search or hallucinate chunk IDs; for those models, skip tools and use passive `store.search(query, window=1, max_chars=..., best_last=True)` pre-retrieval instead.
- **Why `ToolKit` marks repeat hits inline (`[cid=42/500 | already shown]`):** Hiding previously seen `cid`s from subsequent searches forces low-relevance distractors into the prompt when a model re-queries a topic. Marking them inline preserves ranking fidelity while signaling that the span is already in L1.
- **Incremental vs. cold-start CPU indexing:** In live agentic sessions, only a few chunks spill out of L1 per turn (`~40–150 ms` on CPU, invisible alongside generation). Cold dense-embedding an entire `1M`-token repo from scratch on CPU is a one-time worst case — amortize it via `snapshot()` checkpoints, or ingest with `embed=False` for instant BM25 (`2.2s` at `4M` tokens).

---

## Crates & Examples

| Path | Artifact / Role |
| :--- | :--- |
| `crates/cogcache-core` | Rust library (`cogcache_core`): core engine, `OnnxEmbeddingGemma2`, `CogCacheManager`, `CogCacheToolKit` |
| `crates/cogcache-ffi` | `libcogcache_ffi.so` / `.a` + `include/cogcache.h`: pure C11 ABI (zero Python) |
| `crates/cogcache-py` | `cogcache` Python wheel (`PyO3`, `abi3-py39`, zero PyTorch) |
| [examples/vllm_agent.py](examples/vllm_agent.py) | Minimal zero-PyTorch agent wiring `store.toolkit()` to `vLLM` / `llama-server` (`google/gemma-4-E4B-it`, `Qwen/Qwen3.5-4B`) |
| [examples/benchmark_4m.py](examples/benchmark_4m.py) | Live `32K → 4M` scaling comparison vs. Full KV (plus `--no-llm` CPU-only mode) |
| [examples/c_smoke.c](examples/c_smoke.c) | Pure C11 zero-Python smoke test covering store, notes, `ToolKit`, and snapshot serialization |

See **[examples/README.md](examples/README.md)** for complete setup instructions and `vLLM` launch flags.

---

## Integrating with Agentic LLMs

- **In-Process Harness + `ToolKit` (tested end-to-end):** Embed `CogCache` directly inside your Rust, Python, or C/C++ agent loop (see [examples/vllm_agent.py](examples/vllm_agent.py)). The harness automatically spills evicted turns and bulky tool outputs into `cc.ingest(...)`, injects `tk.system_prompt()`, passes `tk.schemas("openai")`, and routes `tk.handles_tool(name)` calls to `tk.call(name, args)`.
- **Other Integration Patterns (supported by `ToolKit`, not yet packaged as standalone binaries):**
  - **MCP server (`stdio`):** `tk.schemas("mcp")` and `tk.call(...)` map directly onto MCP `tools/list` and `tools/call` for external hosts like Claude Code, Cursor, or Zed (pair with a compaction hook or repo indexer for automatic ingest).
  - **CLI + Agent Skill (`SKILL.md`):** Wrap `ingest`/`search`/`expand`/`note` in a small CLI for shell-capable coding agents without running a server.
  - **Python agent frameworks (LangGraph, OpenAI Agents SDK, PydanticAI):** Register `tk.schemas()` + `tk.call()` as tools and hook `cc.ingest()` into context-trimming middleware.

---

## Build & Test
```bash
cargo test --workspace
cargo build --release -p cogcache-ffi
```
