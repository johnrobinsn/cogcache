# CogCache Examples

Runnable end-to-end examples showing how to wire the native Rust **`cogcache`** engine (CPU Q4 ONNX `EmbeddingGemma-2`, **`0 MB` GPU VRAM**, zero PyTorch) to a live LLM or pure C11 application.

| File | Stack | What it shows |
| :--- | :--- | :--- |
| [vllm_agent.py](vllm_agent.py) | Python (stdlib `urllib` + Rust `cogcache`, zero PyTorch) | Full multi-turn OpenAI tool-calling loop powered by `store.toolkit()` (`schemas("openai")`, `system_prompt()`, `call(...)`) over an ephemeral `:memory:` store against any OpenAI-compatible server (`vLLM`, `llama-server`, etc.) |
| [benchmark_4m.py](benchmark_4m.py) | Python (stdlib `urllib` + Rust `cogcache`, zero PyTorch) | Progressive **`32K → 115K → 512K → 1M → 4M`** live scaling benchmark comparing native Full KV (up to `128K` ceiling) against Rust `CogCache` on 6 superseded, 2-hop, mid-stream, and zero-overlap semantic tasks (plus `--no-llm` CPU-only mode) |
| [c_smoke.c](c_smoke.c) | Pure C11 (`cogcache.h` + `libcogcache_ffi`, zero Python) | In-memory working notes + paged ingest, shared CPU ONNX hybrid search, span expansion, and portable byte-snapshot serialization |

---

## Important Caveat: Tool-Calling Model Quality

CogCache supports two retrieval modes through the unified `search(...)` API:

1. **Active Page-Fault Tools (`memory_search` + `memory_expand`) — Recommended for strong tool-calling models:**
   The model sees a tiny pinned outline note (~350 tokens) and actively calls `memory_search(query)` and `memory_expand(cid, before, after)` to page evicted spans back into active context on demand.
   **Caveat:** Active tool calling requires a model with reliable native function calling and disciplined search behavior.
   - **Too weak (`< 3B` / weak tool callers):** In our tests, `google/gemma-4-E2B-it` (`2.3B` effective) over-searched on `88%` of questions and occasionally hallucinated invalid chunk IDs, *dropping* LoCoMo accuracy from `47%` (passive) to `39%` (tools).
   - **Works well (`>= 4B` strong native tool callers):** **`google/gemma-4-E4B-it`** (`4.5B` effective, Apache 2.0), **`Qwen/Qwen3.5-4B`** (with `qwen3_coder` tool parser), and RLVR-trained tool models like **[`johnrobinsn/CogCore-Qwen3.5-4B`](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B)** ([FP8](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B-FP8) / [GGUF](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B-GGUF)) — as well as larger 14B–31B+ / frontier API models — issue surgical, low-turn queries and match or beat native `128K–256K` Full KV at `5×–89×` less KV-cache VRAM.
2. **Passive Pre-Retrieval (`store.search(..., window=1, max_chars=..., best_last=True)`) — Fallback for non-tool-calling / small models:**
   If your target model does not support reliable function calling, skip tool definitions and inject `store.search(question, top_k=6, window=1, max_chars=6000, best_last=True)` directly into the prompt (this is still enough for `100%` Recall@6 on `NoLiMa` and `96%` on `TTL-Bank77`).

---

## 1. Wiring `google/gemma-4-E4B-it` via `vLLM` (`vllm_agent.py`)

### Build the zero-PyTorch Python extension
```bash
cd crates/cogcache-py
maturin develop --release
```

### Start `vLLM` with native Gemma 4 tool calling
```bash
vllm serve google/gemma-4-E4B-it \
  --port 8199 \
  --max-model-len 131072 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --served-model-name gemma4-e4b
```

*(For **`Qwen/Qwen3.5-4B`** or **[`johnrobinsn/CogCore-Qwen3.5-4B`](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B)**, serve with `--tool-call-parser qwen3_coder --reasoning-parser qwen3` and pass `--model ...` to the script.)*

### Run the demo
```bash
python3 examples/vllm_agent.py --base-url http://127.0.0.1:8199 --model gemma4-e4b
```

Expected output (verified live on `google/gemma-4-E4B-it` with CPU Q4 ONNX embeddings):
```text
1) Opening ephemeral :memory: CogCache (auto-loads shared CPU ONNX EmbeddingGemma-2, 0 MB GPU VRAM)...
2) Ingesting 200-session synthetic history...
   Ingested 200 chunks | :memory: DB = 0.56 MB

3) Asking gemma4-e4b: What is the FINAL launch codename of Maya's mentor's secret project?
   Answer:      Project Solaris-7
   Tool trace:  ["memory_search('Maya mentor secret project codename')", 'FINAL:Project Solaris-7']
   Peak tokens: 2,114 | Wall: 32.86s
```

---

## 2. Scaling to 4M Tokens vs. Full KV (`benchmark_4m.py`)

To demonstrate **`O(1)` GPU KV-cache scaling far beyond a model's physical context limit**, [benchmark_4m.py](benchmark_4m.py) generates a deterministic operations + memo stream from **`32K` up to `4,194,566` real tokens** (`~1.72 chars/tok`, calibrated on `Gemma 4 E4B`'s tokenizer) with 6 buried tasks: 3-revision superseded config, split-chunk superseded policy, two 2-hop entity/incident lookups, a 47%-depth mid-stream needle, and a zero-lexical-overlap semantic needle (`sqlite-vec`). Bulk telemetry logs are indexed in `zlib` + FTS5 while all narrative `[MEMO]`/`[DECISION]`/`[POSTMORTEM]` entries (hundreds of distractors + needles) are also dense-embedded via CPU ONNX `EmbeddingGemma-2` (`0 MB` GPU VRAM).

```bash
# Live Full KV (up to 128K ceiling) vs. Rust CogCache (32K -> 4M) on Gemma 4 E4B:
python3 examples/benchmark_4m.py --base-url http://127.0.0.1:8199 --model gemma4-e4b

# Or run CPU-only Rust storage & search scaling (no GPU / LLM server needed):
python3 examples/benchmark_4m.py --no-llm
```

### Live Measured Results (`google/gemma-4-E4B-it`, `vLLM` with CUDA graphs, `max_model_len=131,072`)

| Context Scale | Real Tokens | `Gemma 4 E4B` **Full KV** Acc | `Gemma 4 E4B` **Full KV** VRAM & Latency | **Rust `CogCache`** Acc | **Rust `CogCache`** KV VRAM | **Rust `CogCache`** Query Latency (6 Qs) | Host `:memory:` RAM & Ingest |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32K`** | `32,748` | `83.3%` (`5/6`) | `561.9 MB` (`10.7s`) | **`100.0%` (`6/6`)** | **`49.9 MB`** (`11.3×` less) | **`6.3s`** (`1.7×` faster) | `0.96 MB` (`4.5s`) |
| **`115K`** | `114,973` | `100.0%` (`6/6`) | `1,909.2 MB` (`42.6s`) | **`100.0%` (`6/6`)** | **`50.5 MB`** (`37.8×` less) | **`7.8s`** (**`5.5×` faster**) | `1.13 MB` (`13.1s`) |
| **`512K`** | `~524,325` | *Exceeds `128K` limit* | *~`8.4 GB` theoretical KV* | **`100.0%` (`6/6`)** | **`50.2 MB`** | **`7.6s`** | `1.93 MB` (`20.9s`) |
| **`1M`** | `~1,048,588` | *Exceeds `128K` limit* | *~`16.8 GB` theoretical KV* | **`100.0%` (`6/6`)** | **`49.9 MB`** | **`7.0s`** | `2.93 MB` (`21.5s`) |
| **`4M`** | **`~4,194,566`** | *Exceeds `128K` limit* | *~`67.1 GB` theoretical KV*\* | **`100.0%` (`6/6`)** | **`50.1 MB`** (**`1,340×` less**) | **`6.8s`** (`42.8 ms` search) | **`8.86 MB`** (`20.5s`) |

*\*`67.1 GB` is for `Gemma 4 E4B`'s heavily KV-shared architecture (only 4 full-attention layers, `16 KiB/tok` BF16). On standard full-attention 4B–8B GQA models like `Llama-3.1-8B` or `Qwen3-4B/8B` (`128–144 KiB/tok`), `4M` tokens of BF16 KV cache takes `~550–620 GB`.*

Notice the flat **`O(1)` curve** across a **`128×`** increase in context length (`32K → 4.19M`): GPU KV VRAM stays pinned at **`~50 MB`**, end-to-end query time stays pinned at **`6.3–7.8s`** (`5.5×` faster than `115K` Full KV), and the entire `4.19M`-token searchable archive lives in **`8.86 MB` of host `:memory:` SQLite RAM**.

---

## 3. Measured Performance on Standard Long-Context Benchmarks (`0 MB` Embedder VRAM)

### Headline Public Model: `google/gemma-4-E4B-it` (`128K` Full KV vs. Rust `CogCache` + CPU Q4 ONNX)

Evaluated end-to-end using [vllm_agent.py](vllm_agent.py) + the native Rust `cogcache` extension (`0 MB` GPU VRAM for embeddings, ephemeral `:memory:` SQLite + FTS5 + `sqlite-vec int8[768]`) against `google/gemma-4-E4B-it` running at its native `128K` (`131,072`) Full KV ceiling:

| Benchmark | Context | `Gemma 4 E4B` **Full KV (`128K`)** | `Gemma 4 E4B` **Rust `CogCache`** | Full KV VRAM | `CogCache` KV VRAM | KV Savings | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **NoLiMa Zero-Overlap `32K`** | `21K` tok | `80.0%` (`232s`) | **`85.0%`** (`149s`) | `367.9 MB` | **`35.8 MB`** | **`10.3×`** | `100%` Recall@6, `1.14 MB` RAM |
| **NoLiMa Zero-Overlap `100K`** | `64K` tok | `90.0%` (`190s`) | **`90.0%`** (`153s`) | `1,066.3 MB` | **`35.0 MB`** | **`30.5×`** | `100%` Recall@6, `3.24 MB` RAM |
| **LoCoMo-MC10** (`n=100`, Tool-Cold) | `~25K` tok | **`71.0%`** (`2,857s`) | **`69.0%`** (`2,567s`) | `399.5 MB` | **`86.9 MB`** | **`4.6×`** | `0` trunc vs `8`; `adversarial=85% vs 60%`, `temporal=55% vs 45%` (`115` searches, `15` expand reads) |
| **MemoryAgentBench `CR-SH 64K`** (Tools, `n=25`) | `78K` tok | `64.0%` (`426s`) | **`88.0%`** (`290s`) | `1,304.4 MB` | **`41.9 MB`** | **`31.1×`** | **`+24 pts`** on superseded facts; `0` trunc vs `5`; `2.27 MB` RAM |
| **MemoryAgentBench `TTL-Bank77 100K`** (`n=25`) | `120K` tok | `88.0%` (`27s`) | **`96.0%`** (`88s`) | `1,981.2 MB` | **`22.3 MB`** | **`88.8×`** | **`+8 pts`** on 5,900-shot ICL; `6.15 MB` RAM |
| **5-Benchmark Mean** | `21K–120K` | **`78.6%`** | **`85.6%` (`+7.0`)** | **`1,023.9 MB`** | **`44.4 MB`** | **`23.1×` avg** | Faster on 4/5 splits; `0 MB` embedder VRAM |

**Key takeaway on `Gemma 4 E4B`:** Even against a strong native `128K` Full KV baseline (`78.6%`), Rust `CogCache` lifts accuracy by **`+7.0` points (`85.6%`)** while cutting KV-cache memory by **`4.6×–88.8×`** (`22–87 MB` vs. `368–1,981 MB`). On `LoCoMo-MC10`, `Gemma 4 E4B` is slightly conservative on multi-hop follow-up tool calls (`multi_hop=65%` vs. Full KV `90%`, `-2 pts` overall), while crushing adversarial (`85%` vs `60%`) and temporal (`55%` vs `45%`) questions.

### Large-Codebase Benchmarks: `LongCodeQA` (`32K → 1M`) & `RepoQA` (6 Languages) on `google/gemma-4-E4B-it`

Replacing the outline note with a zero-LLM-cost **Repo Map note** (file paths, `cid` ranges, and top-level `def`/`class`/`fn`/`struct`/`func` symbols extracted on ingest) turns `CogCache` into a self-contained semantic + lexical codebase memory engine:

#### `LongCodeQA` (`Steefano/LCB`, `n=150` real GitHub repo MCQs across 13 open-source repos)

| Repo Scale (`n=25` each) | Real Repos | No-Context Control | `Gemma 4 E4B` **Full KV (`128K`)** | **Rust `CogCache` + Repo Map** | Full KV VRAM | `CogCache` KV VRAM | Host RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32K`** (`27K` tok) | `decorator` | `40.0%` | `44.0%` (`86s`) | **`56.0%` (+12.0)** | `478.6 MB` | **`78.5 MB`** (`6.1×` less) | `1.05 MB` |
| **`64K`** (`57K` tok) | `h11`, `toolbelt`, `requests-oauthlib` | `28.0%` | `44.0%` (`147s`) | **`64.0%` (+20.0)** | `975.0 MB` | **`95.6 MB`** (`10.2×` less) | `1.17 MB` |
| **`128K`** (`100K` tok) | `tomlkit`, `pyyaml` | `48.0%` | `60.0%` (`171s`) | **`76.0%` (+16.0)** | `1,670.2 MB` | **`101.5 MB`** (`16.5×` less) | `1.25 MB` |
| **`256K`** | `click`, `oauthlib`, `distlib` | `52.0%` | *OOC (`>128K`, ~`3.9 GB`)* | **`64.0%`** | *~`3.9 GB`* | **`109.3 MB`** | `1.86 MB` |
| **`512K`** | `alembic`, `psycopg2` | `52.0%` | *OOC (`>128K`, ~`7.4 GB`)* | **`72.0%`** | *~`7.4 GB`* | **`106.5 MB`** | `3.43 MB` |
| **`1M`** | `RapidFuzz`, `PyOxidizer` | `44.0%` | *OOC (`>128K`, ~`14.6 GB`)* | **`76.0%` (+32 over NoCtx)** | *~`14.6 GB`* | **`108.3 MB`** (`135×` less) | **`5.26 MB`** |
| **`32K–128K` Mean (`n=75`)** | 6 repos | `38.7%` | **`49.3%`** (`403s`) | **`65.3%` (+16.0 pts!)** (`318s`) | `1,041 MB` | **`91.9 MB`** (`11.3×` less) | `1.16 MB` |

#### `RepoQA` — Identifier-Free Searching Needle Function (`6` languages: Python, C++, Java, TypeScript, Rust, Go)

| Tier (`n=30` SNF tasks each) | Real Repos | `Gemma 4 E4B` **Full KV (`128K`)** | **Rust `CogCache` (CPU ONNX `sqlite-vec`)** | KV Savings |
| :--- | :--- | :---: | :---: | :---: |
| **Fits `128K` (`75K–270K` chars)** | `marshmallow`, `uvw`, `retrofit`, `express`, `tokio-rs/tracing`, `nsq` | `73.3%` fn / `76.7%` file (`883 MB` KV) | **`90.0%` fn (`+16.7`) / `96.7%` file (`+20.0`)** (`82 MB` KV, `1.17 MB` RAM) | **`10.8×`** |
| **Exceeds `128K` (`407K–757K` chars)** | `poetry`, `polybar`, `gctoolkit`, `openai-node`, `helix`, `frp` | *OOC (`>128K` ceiling)* | **`63.3%` fn / `83.3%` file** (`98 MB` KV, `1.67 MB` RAM) | **∞** |

*(Note on indexing time: in normal incremental agentic/chat usage, only a few chunks spill out of active context per turn — `~40–150 ms` on CPU, invisible alongside LLM generation. The benchmark's cold-start dense indexing of an entire `1M`-token repo from scratch is a one-time worst case amortized across queries, checkpointable via `snapshot()`, or avoidable via instant FTS5 ingest [`2.2s` @ `4M` tok] + background dense backfill / optional GPU ONNX EP.)*

### Reference: `Qwen3.5-4B` & [`johnrobinsn/CogCore-Qwen3.5-4B`](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B) (`256K` Full KV vs. `CogCache` Tools)

Models with stronger multi-step tool-calling discipline close even the `LoCoMo` multi-hop gap and rescue hybrid linear-attention models from `256K` Full KV collapse:

| Benchmark | Stock `Qwen3.5-4B` Full KV (`256K`) | Stock `Qwen3.5-4B` + `CogCache` | `CogCore-v91` Full KV (`256K`) | `CogCore-v91` + `CogCache` | Peak KV Savings |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MemoryAgentBench Mean (`n=125`)** | `4.8%` | `76.8%` | `40.0%` | **`79.2%`** (`CR-SH=96%`) | **`21×–61×`** |
| **LongMemEval_S (`n=48`, 31B Judge)** | `4.2%` | **`70.8%`** | `66.7%` | **`68.8%`** (`512s` vs `699s`) | **`16×`** |
| **LoCoMo-MC10 (`n=100`, Tool-Cold)** | `44.0%` | `72.0%` | **`77.0%`** | **`76.0%`** (`multi_hop=80%`, `2.6×` faster) | **`3.9×`** |
| **LongBench v2 (`n=48`)** | `10.4%` | `33.3%` | `22.9%` | **`35.4%`** (`2×` faster) | **`12×–24×`** |
| **NoLiMa `128K` / `E3-Long 4M`** | `45.0%` / OOM | `25.0%*` / `60.0%*` | `90.0%` / OOM | **`95.0%` / `100.0%`** (`23.5 MB` RAM) | **`43×` / ∞** |

---

## 4. Pure C11 Example (Zero Python — `c_smoke.c`)

```bash
cargo build --release -p cogcache-ffi
gcc -O2 examples/c_smoke.c -I crates/cogcache-ffi/include \
  -L target/release -lcogcache_ffi -Wl,-rpath,$PWD/target/release \
  -o /tmp/cogcache_c_smoke
/tmp/cogcache_c_smoke
```
