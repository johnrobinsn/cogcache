#!/usr/bin/env python3
"""Minimal zero-PyTorch example wiring the Rust `cogcache` module to any OpenAI-compatible
tool-calling LLM server (e.g. `vLLM` serving `google/gemma-4-E4B-it` or `Qwen/Qwen3.5-4B`).

Requirements:
  - Build/install `cogcache` Python binding from `crates/cogcache-py` (`maturin develop --release`)
  - Zero PyTorch, zero `transformers`, zero `numpy` (uses stdlib `urllib` + CPU ONNX `EmbeddingGemma-2`)

Example vLLM server command (Gemma 4 E4B):
  vllm serve google/gemma-4-E4B-it \
      --port 8199 --max-model-len 131072 \
      --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from typing import Any

import cogcache


COGCACHE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "l3_search",
            "description": (
                "Search evicted L3 virtual memory using hybrid BM25 keyword + semantic vector search. "
                "Returns matching chunk IDs ([cid=...]) and excerpts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Focused query with entities, dates, technical terms, or concepts.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of hits to return (1-8, default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "l3_read_neighbors",
            "description": (
                "Read contiguous chunks immediately before and after a specific chunk ID (cid) "
                "from L3 memory to inspect surrounding turns, dates, or lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cid": {"type": "integer", "description": "Integer chunk ID (cid) to inspect."},
                    "before": {"type": "integer", "description": "Preceding chunks (0-6, default 2)."},
                    "after": {"type": "integer", "description": "Following chunks (0-6, default 2)."},
                },
                "required": ["cid"],
            },
        },
    },
]


def chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ask_with_cogcache(
    store: cogcache.CogCache,
    question: str,
    *,
    base_url: str,
    model: str,
    l2_outline: str = "",
    enable_thinking: bool = True,
    max_tool_steps: int = 4,
    max_tokens: int = 1024,
    answer_instruction: str = "Give a concise, accurate answer.",
) -> dict[str, Any]:
    """Run a multi-turn OpenAI tool-calling loop backed by an ephemeral Rust CogCache store."""
    t0 = time.perf_counter()
    max_cid = max(1, int(store.stats()["next_cid"]) - 1)
    sys_prompt = (
        "You are a precise assistant with CogCache L1-L3 virtual memory over a long history.\n"
        "Use `l3_search(query)` to locate relevant chunks and `l3_read_neighbors(cid, before, after)` "
        "to inspect surrounding context when needed.\n"
        f"Valid chunk IDs (cid) are integers in 1..{max_cid}. Make at most {max_tool_steps} tool calls.\n"
        f"Final answer format: {answer_instruction}"
    )

    user_parts = []
    if l2_outline:
        user_parts.append(l2_outline)
    user_parts.append(f"## Question\n{question}\n\n{answer_instruction}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    seen_cids: set[int] = set()
    actions: list[str] = []
    peak_tokens = 0
    searches = 0
    reads = 0

    for step in range(max_tool_steps + 1):
        allow_tools = step < max_tool_steps
        data = chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            tools=COGCACHE_TOOLS if allow_tools else None,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        )
        msg = data["choices"][0]["message"]
        usage = data.get("usage", {})
        peak_tokens = max(peak_tokens, int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)))
        tcalls = msg.get("tool_calls") or []

        if tcalls and allow_tools:
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcalls})
            for tc in tcalls[:3]:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)

                if fname == "l3_search":
                    q_str = str(args.get("query") or "").strip()
                    top_k = max(1, min(int(args.get("top_k") or 5), 8))
                    hits = store.l3_search(q_str, top_k=top_k + 2, mode="hybrid", snippet_chars=360)
                    lines, top_new = [], None
                    for h in hits:
                        cid = int(h["cid"])
                        if cid in seen_cids:
                            lines.append(f"- [cid={cid} | already shown] {h['snippet'][:140]}")
                        else:
                            lines.append(f"- [cid={cid} | {h['ref']}] {h['snippet']}")
                            seen_cids.add(cid)
                            if top_new is None:
                                top_new = cid
                        if len(lines) >= top_k:
                            break
                    expand = ""
                    if top_new is not None:
                        nb = store.l3_read_neighbors(top_new, before=1, after=1, max_chars=2400)
                        for ch in nb["chunks"]:
                            seen_cids.add(int(ch["cid"]))
                        expand = f"\n\n[Expanded cid {nb['cid_lo']}..{nb['cid_hi']}]\n{nb['text']}"
                    tool_out = f"l3_search('{q_str}'):\n" + ("\n".join(lines) if lines else "(no matches)") + expand
                    searches += 1
                    actions.append(f"l3_search({q_str!r})")
                elif fname == "l3_read_neighbors":
                    cid = int(args.get("cid", -1))
                    bef = max(0, min(int(args.get("before", 2)), 6))
                    aft = max(0, min(int(args.get("after", 2)), 6))
                    if cid < 1 or cid > max_cid:
                        tool_out = f"Error: cid={cid} out of valid range 1..{max_cid}."
                    else:
                        nb = store.l3_read_neighbors(cid, before=bef, after=aft, max_chars=4500)
                        for ch in nb["chunks"]:
                            seen_cids.add(int(ch["cid"]))
                        tool_out = f"[L3 chunks cid {nb['cid_lo']}..{nb['cid_hi']}]\n{nb['text']}"
                    reads += 1
                    actions.append(f"l3_read_neighbors({cid}, {bef}, {aft})")
                else:
                    tool_out = f"Unknown tool: {fname}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{step}"),
                        "name": fname,
                        "content": tool_out,
                    }
                )

            if step + 1 == max_tool_steps:
                messages.append({"role": "user", "content": f"Tool budget reached. Now give your final answer. {answer_instruction}"})
            continue

        content = (msg.get("content") or "").strip()
        if not content:
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if reasoning:
                content = reasoning.splitlines()[-1].strip()
        actions.append(f"FINAL:{content[:48]}")
        return {
            "answer": content,
            "steps": step,
            "searches": searches,
            "reads": reads,
            "peak_tokens": peak_tokens,
            "wall_s": round(time.perf_counter() - t0, 2),
            "actions": actions,
        }

    return {"answer": "", "steps": max_tool_steps, "searches": searches, "reads": reads, "peak_tokens": peak_tokens, "wall_s": round(time.perf_counter() - t0, 2), "actions": actions}


def main() -> None:
    ap = argparse.ArgumentParser(description="CogCache + vLLM tool-calling agent demo (zero PyTorch)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8199")
    ap.add_argument("--model", default="gemma4-e4b")
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    print("1) Loading CPU ONNX EmbeddingGemma-2 (auto-downloads from HuggingFace, 0 MB GPU VRAM)...")
    emb = cogcache.OnnxEmbedder(intra_threads=8, batch_size=16)

    print("2) Ingesting 200-session synthetic history into ephemeral :memory: CogCache...")
    cc = cogcache.CogCache(embedder=emb, chunk_chars=240, l3_max_mb=64.0)
    chunks = []
    for i in range(200):
        if i == 12:
            txt = "[session_2 | 2026-02-10] Maya told everyone that her thesis advisor and mentor is Dr. Viktor Orlov."
        elif i == 185:
            txt = "[session_19 | 2026-09-22] In a closed-door review, Dr. Viktor Orlov unveiled his secret project codename: Project Helios-9."
        elif i == 186:
            txt = "[session_19 | 2026-09-22] Immediately after the review, Dr. Orlov renamed Project Helios-9 to Project Solaris-7 for final launch."
        else:
            txt = f"[session_{(i//10)+1} | 2026-{(i%11)+1:02d}-{(i%27)+1:02d}] Routine standup log {i}: reviewed CI pipeline latency and ticket queue."
        chunks.append((txt, i * 30))
    cc.ingest_l3_chunks(chunks, ref_name="demo-history", embed_dense=True)
    outline = cc.build_l2_outline(slug="timeline", title="Conversation Session Timeline", max_entries=24)
    st = cc.stats()
    print(f"   Ingested {st['l3_chunks']} chunks | :memory: DB = {st['used_bytes']/1e6:.2f} MB")

    q = "What is the FINAL launch codename of Maya's mentor's secret project?"
    print(f"\n3) Asking {args.model}: {q}")
    res = ask_with_cogcache(
        cc,
        q,
        base_url=args.base_url,
        model=args.model,
        l2_outline=outline,
        enable_thinking=not args.no_thinking,
        answer_instruction="Reply with ONLY the exact project codename.",
    )
    print(f"   Answer:      {res['answer']}")
    print(f"   Tool trace:  {res['actions']}")
    print(f"   Peak tokens: {res['peak_tokens']:,} | Wall: {res['wall_s']}s")


if __name__ == "__main__":
    main()
