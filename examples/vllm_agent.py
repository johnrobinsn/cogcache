#!/usr/bin/env python3
"""Minimal zero-PyTorch example wiring the Rust `cogcache` ToolKit to any OpenAI-compatible
tool-calling LLM server (e.g. `vLLM` serving `google/gemma-4-E4B-it` or `Qwen/Qwen3.5-4B`).

Requirements:
  - Build/install `cogcache` Python binding from `crates/cogcache-py` (`maturin develop --release`)
  - Zero PyTorch, zero `transformers`, zero `numpy` (uses stdlib `urllib` + CPU ONNX `EmbeddingGemma-2`)

Example vLLM server command (Gemma 4 E4B):
  vllm serve google/gemma-4-E4B-it \
      --port 8199 --max-model-len 131072 \
      --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
      --served-model-name gemma4-e4b
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from typing import Any

import cogcache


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
    outline: str = "",
    include_notes: bool = False,
    enable_thinking: bool = True,
    max_tool_steps: int = 4,
    max_tokens: int = 1024,
    answer_instruction: str = "Give a concise, accurate answer.",
) -> dict[str, Any]:
    """Run a multi-turn OpenAI tool-calling loop backed by `store.toolkit()`."""
    t0 = time.perf_counter()
    tk = store.toolkit(
        include_notes=include_notes,
        auto_expand_top=1,
        max_tool_chars=4500,
        snippet_chars=360,
    )
    tool_schemas = tk.schemas("openai")

    sys_prompt = (
        f"{tk.system_prompt(include_notes=include_notes, include_outline=not bool(outline))}\n"
        f"Make at most {max_tool_steps} tool calls.\n"
        f"Final answer format: {answer_instruction}"
    )

    user_parts = []
    if outline:
        user_parts.append(outline)
    user_parts.append(f"## Question\n{question}\n\n{answer_instruction}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    actions: list[str] = []
    peak_tokens = 0

    for step in range(max_tool_steps + 1):
        allow_tools = step < max_tool_steps
        data = chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            tools=tool_schemas if allow_tools else None,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        )
        msg = data["choices"][0]["message"]
        usage = data.get("usage", {})
        peak_tokens = max(
            peak_tokens,
            int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
        )
        tcalls = msg.get("tool_calls") or []

        if tcalls and allow_tools:
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcalls})
            for tc in tcalls[:3]:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)

                tool_out = tk.call(fname, raw_args)
                actions.append(f"{fname}({args_str[:60]})")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{step}"),
                        "name": fname,
                        "content": tool_out,
                    }
                )

            if step + 1 == max_tool_steps:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool budget reached. Now give your final answer. {answer_instruction}",
                    }
                )
            continue

        content = (msg.get("content") or "").strip()
        if not content:
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if reasoning:
                content = reasoning.splitlines()[-1].strip()
        actions.append(f"FINAL:{content[:48]}")
        tk_st = tk.stats()
        return {
            "answer": content,
            "steps": step,
            "searches": tk_st["search_calls"],
            "reads": tk_st["expand_calls"],
            "peak_tokens": peak_tokens,
            "wall_s": round(time.perf_counter() - t0, 2),
            "actions": actions,
        }

    tk_st = tk.stats()
    return {
        "answer": "",
        "steps": max_tool_steps,
        "searches": tk_st["search_calls"],
        "reads": tk_st["expand_calls"],
        "peak_tokens": peak_tokens,
        "wall_s": round(time.perf_counter() - t0, 2),
        "actions": actions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CogCache + vLLM tool-calling agent demo (zero PyTorch)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8199")
    ap.add_argument("--model", default="gemma4-e4b")
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    print("1) Opening ephemeral :memory: CogCache (auto-loads shared CPU ONNX EmbeddingGemma-2, 0 MB GPU VRAM)...")
    cc = cogcache.CogCache(max_mb=64.0, chunk_chars=240)

    print("2) Ingesting 200-session synthetic history...")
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
    cc.ingest_chunks(chunks, source="demo-history", embed=True)
    outline = cc.build_outline_note(key="timeline", title="Conversation Session Timeline", max_entries=24)
    st = cc.stats()
    print(f"   Ingested {st['chunks']} chunks | :memory: DB = {st['used_bytes']/1e6:.2f} MB")

    q = "What is the FINAL launch codename of Maya's mentor's secret project?"
    print(f"\n3) Asking {args.model}: {q}")
    res = ask_with_cogcache(
        cc,
        q,
        base_url=args.base_url,
        model=args.model,
        outline=outline,
        enable_thinking=not args.no_thinking,
        answer_instruction="Reply with ONLY the exact project codename.",
    )
    print(f"   Answer:      {res['answer']}")
    print(f"   Tool trace:  {res['actions']}")
    print(f"   Peak tokens: {res['peak_tokens']:,} | Wall: {res['wall_s']}s")


if __name__ == "__main__":
    main()
