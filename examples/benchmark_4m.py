#!/usr/bin/env python3
"""Large-context scaling demonstration: 32K -> 100K -> 512K -> 1M -> 4M tokens.

Compares native Full KV (up to the model's 128K ceiling) against the zero-PyTorch
Rust `cogcache` engine (ephemeral `:memory:` SQLite + FTS5 + CPU Q4 ONNX
`sqlite-vec` + native tool calling `l3_search` / `l3_read_neighbors`).

Features 6 non-trivial tasks buried across the full stream depth (5%..96%):
  1. 3-revision superseded config value (must find highest-cid / latest override)
  2. 2-revision superseded policy split across adjacent chunks (tests neighbor read)
  3. 2-hop entity -> artifact lookup (Project Borealis -> lead architect -> hash)
  4. 2-hop incident -> root cause lookup (INC-4092 -> shard -> postmortem cause)
  5. Mid-stream needle at 47% depth (classic lost-in-the-middle)
  6. Zero-lexical-overlap semantic needle at 63% depth (tests CPU ONNX sqlite-vec)

Usage:
  # Full live LLM comparison (requires vLLM serving e.g. google/gemma-4-E4B-it):
  python3 examples/benchmark_4m.py --base-url http://127.0.0.1:8199 --model gemma4-e4b

  # CPU-only Rust storage + retrieval scaling test (no GPU / LLM server needed):
  python3 examples/benchmark_4m.py --no-llm
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any
import urllib.error

import cogcache

# Allow running directly from repo root or examples/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_agent import ask_with_cogcache, chat_completion


def estimate_gemma4_e4b_kv_mb(seq_len: int) -> float:
    """Exact BF16 KV cache footprint (MB) for google/gemma-4-E4B-it:
    42 layers, 18 KV-shared -> 24 KV-owner layers:
      - 20 sliding layers (W=512, head_dim=256, 2 KV heads) = ~20.97 MB fixed
      - 4 full-attention layers (global_head_dim=512, 2 KV heads) = 16 KiB/token
    """
    sliding_slots = min(seq_len, 512)
    sliding_b = 20 * 2 * 2 * sliding_slots * 256 * 2
    full_b = 4 * 2 * 2 * seq_len * 512 * 2
    return (sliding_b + full_b) / 1e6


# Structured telemetry logs (timestamps, key=value pairs, numeric IDs) tokenize at
# ~1.72 chars/token on modern BPE tokenizers (verified against google/gemma-4-E4B-it).
CHARS_PER_TOKEN = 1.72


def _build_stream(target_tokens: int, seed: int = 2026) -> tuple[list[tuple[str, int, bool]], str, list[dict[str, Any]]]:
    """Generate a deterministic engineering + memo stream of `target_tokens` real tokens.

    Returns:
      - chunks: list of (text, approx_tok_pos, embed_dense)
        Bulk telemetry logs go to FTS5 + zlib (`embed_dense=False`), while all narrative
        [MEMO]/[DECISION]/[POSTMORTEM] entries (hundreds of distractors + semantic needle)
        are ALSO embedded into CPU `sqlite-vec` (`embed_dense=True`).
      - full_text: joined raw text (only materialized when <= 135K tokens to save RAM)
      - tasks: 6 graded questions with expected substring answers
    """
    rng = random.Random(seed + target_tokens)
    target_chars = int(target_tokens * CHARS_PER_TOKEN)

    services = ["edge-proxy", "billing-api", "ingest-worker", "auth-vault", "search-idx", "metrics-agg", "cache-mesh", "queue-router"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    memo_people = ["Hannah", "Devon", "Priya", "Lukas", "Keiko", "Samir", "Tessa", "Owen"]
    memo_topics = [
        "moved the weekly design critique from Tuesday afternoon to Thursday morning to avoid release freezes",
        "archived the legacy staging snapshots in cold object storage after verifying checksums",
        "replaced the noisy fan tray in rack B14 during the overnight maintenance window",
        "updated the onboarding handbook with clearer steps for local container networking",
        "coordinated with facilities to test the backup generator switchover next Friday",
        "reorganized the Grafana alert routing rules so non-urgent warnings batch hourly",
        "trimmed unused feature flags from the mobile checkout flow before the Q3 audit",
        "scheduled a dry-run failover drill for the read replicas in the Frankfurt cluster",
    ]

    # 8 needle records (6 tasks, including multi-revision overrides & 2-hop links)
    needles: list[tuple[float, str, bool]] = [
        (0.12, "[DECISION | rev-1] Initial deployment spec: telemetry-gateway production listening port is set to 6401.", True),
        (0.18, "[DECISION | rev-1] Database cluster policy: failover quorum threshold is configured to 5 nodes.", True),
        (0.22, "[MEMO | staffing] Executive org update: Dr. Elena Vance has been appointed lead architect of Project Borealis.", True),
        (0.31, "[POSTMORTEM | INC-4092] Incident INC-4092 was traced directly to storage subsystem shard-kestrel-09.", True),
        (0.47, "[DECISION | security] Compliance mandate: cold-storage encryption key rotation cadence is strictly 42 days.", True),
        (0.54, "[DECISION | rev-2] Superseding rev-1: telemetry-gateway production listening port is changed from 6401 to 7118.", True),
        (0.63, "[MEMO | personal] Marcus quietly relocated his weekend sailboat berth from Monterey to Sausalito Harbor before the autumn regatta.", True),
        (0.73, "[POSTMORTEM | storage] Hardware forensic report on shard-kestrel-09 confirmed root cause: NVMe firmware deadlock v4.12.", True),
        (0.78, "[DECISION | rev-2] Superseding rev-1 database cluster policy: failover quorum threshold is raised for high availability.", True),
        (0.7805, "[DECISION | rev-2-cont] The final approved failover quorum threshold override is 7 nodes (effective immediately).", True),
        (0.84, "[MEMO | release] Dr. Elena Vance formally signed off on final production release artifact hash sha256:9f4c-delta-77.", True),
        (0.89, "[DECISION | rev-3 FINAL] Superseding rev-2: telemetry-gateway production listening port is finalized at 8942.", True),
    ]
    needles.sort(key=lambda x: x[0])

    # Cap total narrative distractor memos at ~250 so CPU ONNX embedding stays ~5-8s even at 4M tokens
    # while still populating sqlite-vec with hundreds of realistic semantic distractors.
    est_chunks = max(1, target_chars // 480)
    memo_stride = max(4, est_chunks // 220)

    chunks: list[tuple[str, int, bool]] = []
    cur_chars = 0
    needle_idx = 0
    chunk_i = 0

    while cur_chars < target_chars or needle_idx < len(needles):
        frac = cur_chars / max(1, target_chars)
        while needle_idx < len(needles) and (frac >= needles[needle_idx][0] or cur_chars >= target_chars):
            _, ntxt, nemb = needles[needle_idx]
            day = 1 + int(min(27, frac * 27))
            ts = f"2026-06-{day:02d}T{chunk_i % 24:02d}:{chunk_i % 60:02d}Z"
            line = f"[{ts}] {ntxt}"
            chunks.append((line, int(cur_chars / CHARS_PER_TOKEN), nemb))
            cur_chars += len(line) + 1
            needle_idx += 1

        if cur_chars >= target_chars:
            break

        day = 1 + int(min(27, frac * 27))
        ts = f"2026-06-{day:02d}T{chunk_i % 24:02d}:{chunk_i % 60:02d}Z"
        if chunk_i % memo_stride == 0:
            person = memo_people[rng.randrange(len(memo_people))]
            topic = memo_topics[rng.randrange(len(memo_topics))]
            svc = services[rng.randrange(len(services))]
            txt = f"[{ts}] [MEMO | ops] {person} noted regarding {svc} (ticket OPS-{1000 + (chunk_i % 8999)}): {topic}."
            embed = True
        else:
            # 4 compact telemetry lines per chunk (~480 chars, ~120 tokens)
            lines = []
            for k in range(4):
                svc = services[(chunk_i + k) % len(services)]
                reg = regions[(chunk_i + k) % len(regions)]
                lat = rng.randint(4, 185)
                rps = rng.randint(120, 9800)
                cid_tag = f"req-{chunk_i:06d}-{k}"
                lines.append(
                    f"[{ts}] [INFO] svc={svc} region={reg} trace={cid_tag} status=200 rps={rps} p99_ms={lat} mem_mb={rng.randint(210, 890)}"
                )
            txt = "\n".join(lines)
            embed = False

        chunks.append((txt, int(cur_chars / CHARS_PER_TOKEN), embed))
        cur_chars += len(txt) + 1
        chunk_i += 1

    full_text = "\n".join(c[0] for c in chunks) if target_tokens <= 135_000 else ""

    tasks = [
        {
            "id": "superseded_3rev",
            "question": "What is the FINAL production listening port for telemetry-gateway after all revisions?",
            "gold": "8942",
            "instruction": "Reply with ONLY the final port number.",
        },
        {
            "id": "superseded_neighbor",
            "question": "What is the FINAL approved database failover quorum threshold (number of nodes)?",
            "gold": "7",
            "instruction": "Reply with ONLY the final threshold (e.g., '7 nodes').",
        },
        {
            "id": "two_hop_entity",
            "question": "What production release artifact hash did the lead architect of Project Borealis sign off on?",
            "gold": "9f4c-delta-77",
            "instruction": "Reply with ONLY the exact artifact hash.",
        },
        {
            "id": "two_hop_incident",
            "question": "What specific root cause was confirmed for incident INC-4092?",
            "gold": "v4.12",
            "instruction": "Reply with ONLY the concise root cause.",
        },
        {
            "id": "mid_stream_needle",
            "question": "What is the required cold-storage encryption key rotation cadence?",
            "gold": "42",
            "instruction": "Reply with ONLY the cadence (e.g., '42 days').",
        },
        {
            "id": "semantic_zero_overlap",
            "question": "Which California waterfront town did Marcus move his vessel's mooring to?",
            "gold": "sausalito",
            "instruction": "Reply with ONLY the town/harbor name.",
        },
    ]
    return chunks, full_text, tasks


def _ingest_tiered(cc: cogcache.CogCache, chunks: list[tuple[str, int, bool]], ref_name: str) -> tuple[float, int, int]:
    """Ingest chunks in original chronological order, embedding dense vectors for narrative chunks."""
    t0 = time.perf_counter()
    # Flush contiguous runs of identical embed_dense flag to preserve exact chronological cid ordering
    # while still taking advantage of batch Rust ingestion + batched ONNX embedding.
    n_dense = 0
    n_fts_only = 0
    run: list[tuple[str, int]] = []
    run_dense: bool | None = None

    for txt, pos, is_dense in chunks:
        if run_dense is not None and is_dense != run_dense:
            cc.ingest_l3_chunks(run, ref_name=ref_name, embed_dense=run_dense)
            if run_dense:
                n_dense += len(run)
            else:
                n_fts_only += len(run)
            run = []
        run_dense = is_dense
        run.append((txt, pos))

    if run and run_dense is not None:
        cc.ingest_l3_chunks(run, ref_name=ref_name, embed_dense=run_dense)
        if run_dense:
            n_dense += len(run)
        else:
            n_fts_only += len(run)

    return time.perf_counter() - t0, n_fts_only, n_dense


def run_scale(
    scale_label: str,
    target_tokens: int,
    *,
    emb: cogcache.OnnxEmbedder,
    base_url: str,
    model: str,
    max_model_len: int,
    no_llm: bool,
    enable_thinking: bool,
) -> dict[str, Any]:
    chunks, full_text, tasks = _build_stream(target_tokens)
    total_chars = sum(len(c[0]) + 1 for c in chunks)
    est_tokens = int(total_chars / CHARS_PER_TOKEN)

    # 1. Rust CogCache ingestion into ephemeral :memory: SQLite
    cc = cogcache.CogCache(embedder=emb, chunk_chars=600, l3_max_mb=128.0)
    ingest_s, n_fts, n_dense = _ingest_tiered(cc, chunks, ref_name=f"stream-{scale_label}")
    st = cc.stats()
    ram_mb = round(st["used_bytes"] / 1e6, 2)
    outline = (
        f"Chronological operations & memo stream '{scale_label}': "
        f"{st['l3_chunks']:,} chunks (cids 1..{st['l3_chunks']:,}, ~{est_tokens:,} tokens). "
        f"Higher cid = LATER chronological event; later [DECISION] revisions override earlier ones."
    )

    # Measure raw Rust hybrid search latency across all 6 queries
    t_q = time.perf_counter()
    hit_ok = 0
    for t in tasks:
        hits = cc.l3_search(t["question"], top_k=6, mode="hybrid", snippet_chars=300)
        joined = " ".join(h["snippet"].lower() for h in hits)
        if t["gold"].lower() in joined:
            hit_ok += 1
    avg_search_ms = round(1000.0 * (time.perf_counter() - t_q) / len(tasks), 2)

    row: dict[str, Any] = {
        "scale": scale_label,
        "target_tokens": target_tokens,
        "est_tokens": est_tokens,
        "chunks_total": st["l3_chunks"],
        "chunks_fts_only": n_fts,
        "chunks_dense_embedded": n_dense,
        "ingest_s": round(ingest_s, 2),
        "ram_db_mb": ram_mb,
        "avg_search_ms": avg_search_ms,
        "single_shot_recall6": f"{hit_ok}/{len(tasks)}",
        "theoretical_full_kv_mb": round(estimate_gemma4_e4b_kv_mb(est_tokens), 1),
    }

    if no_llm:
        print(
            f"  [{scale_label:4s} | ~{est_tokens:>9,} tok] "
            f"Ingest={ingest_s:5.2f}s | RAM={ram_mb:6.2f}MB | Search={avg_search_ms:5.2f}ms | "
            f"Theo FullKV={row['theoretical_full_kv_mb']:8.1f}MB",
            flush=True,
        )
        return row

    # 2. Full KV baseline (when stream fits within model's physical max_model_len)
    if target_tokens <= max_model_len - 8_000 and full_text:
        sys_fk = (
            "You are answering a question from a chronological engineering and memo stream. "
            "Later [DECISION] revisions override earlier ones. Follow the exact output format."
        )
        t0 = time.perf_counter()

        def _fk(task: dict[str, Any]) -> tuple[bool, str, int, int]:
            data = chat_completion(
                base_url=base_url,
                model=model,
                messages=[
                    {"role": "system", "content": sys_fk},
                    {"role": "user", "content": f"{full_text}\n\nQuestion: {task['question']}\n{task['instruction']}"},
                ],
                tools=None,
                enable_thinking=enable_thinking,
                max_tokens=1024,
            )
            msg = data["choices"][0]["message"]
            usage = data.get("usage", {})
            ans = (msg.get("content") or "").strip()
            ok = task["gold"].lower() in ans.lower()
            return ok, ans, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

        # Prime prefix cache on Q0, then run Q1..Q5 concurrently
        try:
            fk_res = [_fk(tasks[0])]
            with ThreadPoolExecutor(max_workers=3) as ex:
                fk_res.extend(ex.map(_fk, tasks[1:]))
            fk_wall = round(time.perf_counter() - t0, 1)
            fk_correct = sum(1 for r in fk_res if r[0])
            fk_pt = int(statistics.median(r[2] for r in fk_res))
            fk_kv_mb = round(statistics.median(estimate_gemma4_e4b_kv_mb(r[2] + r[3]) for r in fk_res), 1)
            row["full_kv"] = {
                "status": "ok",
                "correct": fk_correct,
                "total": len(tasks),
                "accuracy": round(100.0 * fk_correct / len(tasks), 1),
                "real_prompt_tokens": fk_pt,
                "median_kv_mb": fk_kv_mb,
                "wall_s": fk_wall,
                "details": [{"id": t["id"], "ok": r[0], "ans": r[1][:80]} for t, r in zip(tasks, fk_res)],
            }
        except urllib.error.HTTPError as exc:
            row["full_kv"] = {
                "status": f"exceeds_context_limit (HTTP {exc.code})",
                "max_model_len": max_model_len,
                "theoretical_kv_mb": row["theoretical_full_kv_mb"],
            }
    else:
        row["full_kv"] = {
            "status": "exceeds_context_limit",
            "max_model_len": max_model_len,
            "theoretical_kv_mb": row["theoretical_full_kv_mb"],
        }

    # 3. Rust CogCache + Native Tool Calling (runs identically at 32K through 4M!)
    t0 = time.perf_counter()

    def _cc(task: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        q_blk = (
            f"{task['question']}\n"
            "Note: For multi-hop questions, run a second l3_search for the intermediate entity/shard. "
            "For superseded policies or split revisions, check for higher-cid updates or call l3_read_neighbors."
        )
        res = ask_with_cogcache(
            cc,
            q_blk,
            base_url=base_url,
            model=model,
            l2_outline=outline,
            enable_thinking=enable_thinking,
            max_tool_steps=4,
            max_tokens=1024,
            answer_instruction=task["instruction"],
        )
        ok = task["gold"].lower() in (res["answer"] or "").lower()
        return ok, res

    with ThreadPoolExecutor(max_workers=3) as ex:
        cc_res = list(ex.map(_cc, tasks))
    cc_wall = round(time.perf_counter() - t0, 1)
    cc_correct = sum(1 for r in cc_res if r[0])
    cc_peak_tok = int(statistics.median(r[1]["peak_tokens"] for r in cc_res))
    cc_kv_mb = round(statistics.median(estimate_gemma4_e4b_kv_mb(r[1]["peak_tokens"]) for r in cc_res), 1)
    cc_searches = sum(r[1]["searches"] for r in cc_res)
    cc_reads = sum(r[1]["reads"] for r in cc_res)

    row["cogcache"] = {
        "correct": cc_correct,
        "total": len(tasks),
        "accuracy": round(100.0 * cc_correct / len(tasks), 1),
        "median_peak_tokens": cc_peak_tok,
        "median_kv_mb": cc_kv_mb,
        "wall_s": cc_wall,
        "searches": cc_searches,
        "reads": cc_reads,
        "details": [{"id": t["id"], "ok": r[0], "ans": r[1]["answer"][:80], "actions": r[1]["actions"]} for t, r in zip(tasks, cc_res)],
    }

    if row["full_kv"]["status"] == "ok":
        fk_str = f"FullKV={row['full_kv']['accuracy']:5.1f}% ({row['full_kv']['correct']}/{len(tasks)}, tok={row['full_kv']['real_prompt_tokens']:,}, KV={row['full_kv']['median_kv_mb']:6.1f}MB, {row['full_kv']['wall_s']:4.1f}s)"
    else:
        fk_str = f"FullKV=  OOC (>128K, theo KV={row['theoretical_full_kv_mb']/1024:4.1f}GB)"

    print(
        f"  [{scale_label:4s} | ~{est_tokens:>9,} tok] "
        f"{fk_str:48s} | "
        f"RustCogCache={row['cogcache']['accuracy']:5.1f}% ({cc_correct}/{len(tasks)}, "
        f"KV={cc_kv_mb:4.1f}MB, RAM={ram_mb:5.2f}MB, idx={ingest_s:4.1f}s, q={cc_wall:4.1f}s, S={cc_searches}, R={cc_reads})",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="CogCache 32K -> 4M scaling benchmark vs Full KV")
    ap.add_argument("--base-url", default="http://127.0.0.1:8199")
    ap.add_argument("--model", default="gemma4-e4b")
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--scales", default="32k,115k,512k,1m,4m", help="Comma-separated scales from {32k,100k,115k,512k,1m,4m}")
    ap.add_argument("--no-llm", action="store_true", help="Run CPU-only Rust storage & search scaling without an LLM server")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--out", default="", help="Optional JSON path to save full results")
    args = ap.parse_args()

    scale_map = {"32k": 32_768, "100k": 100_000, "115k": 115_000, "512k": 524_288, "1m": 1_048_576, "4m": 4_194_304}
    chosen = [s.strip().lower() for s in args.scales.split(",") if s.strip()]

    print("Loading CPU Q4 ONNX EmbeddingGemma-2 (0 MB GPU VRAM, zero PyTorch)...", flush=True)
    emb = cogcache.OnnxEmbedder(intra_threads=8, batch_size=16)

    print(f"\n=== CogCache Large-Context Scaling ({'CPU-Only' if args.no_llm else args.model}) ===", flush=True)
    results = []
    for s in chosen:
        if s not in scale_map:
            raise ValueError(f"Unknown scale '{s}'; choose from {list(scale_map)}")
        results.append(
            run_scale(
                s.upper(),
                scale_map[s],
                emb=emb,
                base_url=args.base_url,
                model=args.model,
                max_model_len=args.max_model_len,
                no_llm=args.no_llm,
                enable_thinking=not args.no_thinking,
            )
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
