#!/usr/bin/env python3
"""Controlled single-GPU live vLLM systems speedup & VRAM audit for LoopBridge.

Runs all 8 isolated single-GPU vLLM servers (GPUs 0..7, ports 8000..8007) in
parallel — one arm per dedicated GPU — measuring real-hardware:
  1. Exact physical VRAM (vLLM Available KV GiB, Policy I-exact Shadow GiB,
     live nvidia-smi memory.used MiB).
  2. Matrix A (Cold Single-Turn Serving): L in {8K, 32K, 128K, 245K} x B in {1, 8, 32}
     with unique prompt prefixes (0% APC), streaming exact TTFT, TPOT (ms/tok),
     per-request & aggregate decode throughput (tok/s), and E2E latency.
  3. Matrix B (Realistic Reasoning Decode): L in {8K, 32K, 128K}, B=1, out=2048.
  4. Matrix C (Synthetic Multi-Turn Prefix-Growth Serving Stress Test): 5-turn growing context starting at
     64K and 128K (+2K fresh block-aligned suffix tokens per turn; 512 decode tokens generated per turn
     without feeding generated assistant tokens back into the next turn's prompt) at B=1 and B=4,
     capturing cumulative wall-clock speedup and steady-state incremental-prefill APC hit rate.
     (Note: because generated assistant tokens are discarded between turns, all arms share the identical
     block-aligned prefix-reuse ratio by construction; text-reencoded assistant-append microbenchmarks
     are in bench_multiturn_systems.py, and true token-ID append-only multi-turn latency is measured in
     live agent runs in Tables 1, 27, 28, and 30.)

Hard wall-clock budget enforced via --max-wall-s (default 720s = 12 min).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import median
from typing import Any

import aiohttp


def load_real_token_pool(data_path: str, model_path: str, target_len: int = 260_000) -> list[int]:
    """Build a realistic non-degenerate token pool from real evaluation text."""
    chunks: list[str] = []
    raw_ids: list[int] = []
    total_chars = 0
    char_budget = target_len * 5
    if data_path and os.path.isdir(data_path):
        for fn in sorted(os.listdir(data_path)):
            if not fn.endswith(".jsonl"):
                continue
            with open(os.path.join(data_path, fn), "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    pids = obj.get("prompt_ids")
                    if isinstance(pids, list) and len(pids) > 64:
                        raw_ids.extend(int(t) for t in pids)
                        if len(raw_ids) >= target_len:
                            break
                        continue
                    for key in ("prompt", "question", "context", "text"):
                        val = obj.get(key)
                        if isinstance(val, str) and len(val) > 200:
                            chunks.append(val)
                            total_chars += len(val)
                            break
                    if total_chars > char_budget:
                        break
            if len(raw_ids) >= target_len or total_chars > char_budget:
                break
    ids: list[int] = raw_ids[:target_len]
    if len(ids) < target_len:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        if not chunks:
            # Deterministic prose fallback if data_path is unavailable
            chunks = [
                "The experimental benchmark evaluates long-context reasoning, multi-hop retrieval, "
                "and iterative tool use across realistic multi-turn serving workloads on modern GPUs. "
                * 500
            ]
        for c in chunks:
            ids.extend(tok.encode(c, add_special_tokens=False))
            if len(ids) >= target_len:
                break
    while len(ids) < target_len:
        ids.extend(ids[: target_len - len(ids)])
    # Filter out any special tokens >= 199000 to avoid accidental EOS/control tokens
    ids = [t if (10 <= t < 199_000) else 279 for t in ids[:target_len]]
    return ids


def make_unique_prompt(pool: list[int], length: int, salt_id: int) -> list[int]:
    """Create an exact-length prompt with a unique 16-token prefix (0% APC hit)."""
    salt = [((salt_id * 9973 + i * 7919) % 100_000) + 1000 for i in range(16)]
    if length <= 16:
        return salt[:length]
    offset = (salt_id * 1009) % max(1, len(pool) - length)
    return salt + pool[offset : offset + length - 16]


def parse_vllm_log_vram(log_path: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "log_path": log_path,
        "model_load_gib": None,
        "available_kv_gib": None,
        "gpu_kv_tokens": None,
        "shadow_gib": 0.0,
        "shadow_bufs": 0,
        "shadow_layers": None,
        "true_shadow_pct_of_kv": 0.0,
        "cudagraph_gib": None,
    }
    if not log_path or not os.path.exists(log_path):
        return out
    txt = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Model loading took ([0-9.]+) GiB", txt)
    if m:
        out["model_load_gib"] = float(m.group(1))
    m = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", txt)
    if m:
        out["available_kv_gib"] = float(m.group(1))
    m = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", txt)
    if m:
        out["gpu_kv_tokens"] = int(m.group(1).replace(",", ""))
    m = re.search(
        r"Policy I-exact Global-3 Shadow allocated:\s*([0-9.]+)\s*GiB.*?(\d+)\s*global pass buffers across layers\s*(\[[^\]]+\])",
        txt,
    )
    if m:
        out["shadow_gib"] = float(m.group(1))
        out["shadow_bufs"] = int(m.group(2))
        out["shadow_layers"] = m.group(3)
    m = re.search(r"CUDA graph pool memory:\s*([0-9.]+)\s*GiB\s*\(actual\)", txt)
    if m:
        out["cudagraph_gib"] = float(m.group(1))
    if out["available_kv_gib"] and out["shadow_gib"]:
        out["true_shadow_pct_of_kv"] = round(100.0 * out["shadow_gib"] / out["available_kv_gib"], 2)
    return out


def query_nvidia_smi_mem() -> dict[int, int]:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        res: dict[int, int] = {}
        for line in raw.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                res[int(parts[0])] = int(parts[1])
        return res
    except Exception:
        return {}


async def fetch_apc_counters(session: aiohttp.ClientSession, url: str) -> tuple[float, float]:
    """Read vLLM Prometheus prefix_cache hits & queries totals."""
    try:
        async with session.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            txt = await resp.text()
    except Exception:
        return (0.0, 0.0)
    hits, queries = 0.0, 0.0
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        if "prefix_cache_hits_total" in line:
            try:
                hits += float(line.rsplit(" ", 1)[-1])
            except ValueError:
                pass
        elif "prefix_cache_queries_total" in line:
            try:
                queries += float(line.rsplit(" ", 1)[-1])
            except ValueError:
                pass
    return (hits, queries)


async def stream_completion(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "skip_special_tokens": False,
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks_with_text = 0
    prompt_tokens = len(prompt_ids)
    completion_tokens = 0
    err: str | None = None

    try:
        async with session.post(
            f"{url}/v1/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {
                    "ok": False,
                    "error": f"HTTP {resp.status}: {body[:200]}",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 0,
                }
            buf = b""
            done = False
            async for raw in resp.content.iter_any():
                buf += raw
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    line = line_b.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        done = True
                        break
                    try:
                        obj = json.loads(data_str)
                    except Exception:
                        continue
                    choices = obj.get("choices") or []
                    if choices:
                        txt = choices[0].get("text")
                        if txt is not None and len(txt) > 0:
                            if first_tok_t is None:
                                first_tok_t = time.perf_counter()
                            chunks_with_text += 1
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens"):
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens"):
                            completion_tokens = int(usage["completion_tokens"])
                if done:
                    break
    except Exception as e:
        err = repr(e)

    t_end = time.perf_counter()
    if err is not None:
        return {"ok": False, "error": err, "prompt_tokens": prompt_tokens, "completion_tokens": 0}
    if completion_tokens == 0:
        completion_tokens = max(1, chunks_with_text)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    e2e_s = t_end - t0
    decode_s = max(1e-6, e2e_s - ttft_s)
    tpot_ms = (decode_s / max(1, completion_tokens - 1)) * 1000.0 if completion_tokens > 1 else 0.0
    return {
        "ok": True,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "e2e_s": e2e_s,
        "tpot_ms": tpot_ms,
        "req_decode_tok_s": (completion_tokens - 1) / decode_s if completion_tokens > 1 else 0.0,
    }


async def run_batch_point(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    pool: list[int],
    prompt_len: int,
    batch_size: int,
    max_tokens: int,
    salt_base: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = [
        stream_completion(
            session,
            url,
            model,
            make_unique_prompt(pool, prompt_len, salt_base + i),
            max_tokens=max_tokens,
        )
        for i in range(batch_size)
    ]
    rows = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    ok_rows = [r for r in rows if r.get("ok")]
    errs = [r.get("error") for r in rows if not r.get("ok")]
    if errs:
        print(
            f"[WARN bench_systems_hero] {len(errs)}/{len(rows)} failed requests in cold sweep "
            f"(L={prompt_len}, B={batch_size}, out={max_tokens}): {errs[:3]}",
            flush=True,
        )
    if not ok_rows:
        return {"prompt_len": prompt_len, "batch": batch_size, "max_tokens": max_tokens, "ok": 0, "n_errors": len(errs), "errors": errs[:3]}
    tot_out = sum(r["completion_tokens"] for r in ok_rows)
    tot_in = sum(r["prompt_tokens"] for r in ok_rows)
    ttfts = [r["ttft_s"] for r in ok_rows]
    tpots = [r["tpot_ms"] for r in ok_rows]
    e2es = [r["e2e_s"] for r in ok_rows]
    return {
        "prompt_len": prompt_len,
        "batch": batch_size,
        "max_tokens": max_tokens,
        "ok": len(ok_rows),
        "n_errors": len(errs),
        "batch_wall_s": round(wall_s, 4),
        "ttft_mean_s": round(sum(ttfts) / len(ttfts), 4),
        "ttft_p50_s": round(median(ttfts), 4),
        "tpot_mean_ms": round(sum(tpots) / len(tpots), 3),
        "tpot_p50_ms": round(median(tpots), 3),
        "e2e_mean_s": round(sum(e2es) / len(e2es), 4),
        "agg_out_tok_s": round(tot_out / max(1e-6, wall_s), 2),
        "agg_total_tok_s": round((tot_in + tot_out) / max(1e-6, wall_s), 2),
        "per_req_decode_tok_s": round(sum(r["req_decode_tok_s"] for r in ok_rows) / len(ok_rows), 2),
    }


async def run_multiturn_apc(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    pool: list[int],
    init_len: int,
    batch_size: int,
    n_turns: int,
    turn_add_tokens: int,
    max_tokens: int,
    salt_base: int,
) -> dict[str, Any]:
    """Simulate realistic multi-turn agentic serving with growing shared prefix."""
    h0, q0 = await fetch_apc_counters(session, url)

    async def one_session(idx: int) -> dict[str, Any]:
        # Each concurrent conversation has its own growing prefix (exact multi-turn APC!)
        cur = make_unique_prompt(pool, init_len, salt_base + idx * 100)
        turn_stats = []
        t_sess0 = time.perf_counter()
        for t in range(n_turns):
            r = await stream_completion(session, url, model, cur, max_tokens=max_tokens)
            turn_stats.append(
                {
                    "turn": t,
                    "prompt_tokens": r.get("prompt_tokens", len(cur)),
                    "ok": r.get("ok", False),
                    "ttft_s": round(r.get("ttft_s", 0.0), 4),
                    "tpot_ms": round(r.get("tpot_ms", 0.0), 3),
                    "e2e_s": round(r.get("e2e_s", 0.0), 4),
                }
            )
            # Note: appends a fresh block-aligned synthetic suffix (without feeding back the generated
            # assistant tokens), so Matrix C isolates steady-state incremental-prefill + shadow-fold
            # overhead at an identical synthetic APC ratio across all arms. Text-reencoded assistant-append
            # microbenchmarks are in bench_multiturn_systems.py, while true token-ID append-only runs are in SWE-bench.
            ext = make_unique_prompt(pool, turn_add_tokens, salt_base + idx * 100 + t + 1)
            cur = cur + ext
        return {
            "session_wall_s": round(time.perf_counter() - t_sess0, 4),
            "turns": turn_stats,
        }

    t0 = time.perf_counter()
    sessions = await asyncio.gather(*[one_session(i) for i in range(batch_size)])
    wall_s = time.perf_counter() - t0
    h1, q1 = await fetch_apc_counters(session, url)
    dh, dq = max(0.0, h1 - h0), max(0.0, q1 - q0)
    apc_pct = round(100.0 * dh / dq, 2) if dq > 0 else None

    # Compute mean turn 0 (cold) vs turns 1..n-1 (warm APC) TTFT & TPOT
    n_mt_errors = sum(1 for s in sessions for tr in s["turns"] if not tr["ok"])
    if n_mt_errors:
        print(
            f"[WARN bench_systems_hero] {n_mt_errors} failed turns in multi-turn APC sweep "
            f"(L={init_len}, B={batch_size}, turns={n_turns})",
            flush=True,
        )
    t0_ttfts = [s["turns"][0]["ttft_s"] for s in sessions if s["turns"] and s["turns"][0]["ok"]]
    warm_ttfts = [
        tr["ttft_s"]
        for s in sessions
        for tr in s["turns"][1:]
        if tr["ok"]
    ]
    warm_tpots = [
        tr["tpot_ms"]
        for s in sessions
        for tr in s["turns"][1:]
        if tr["ok"]
    ]
    sess_walls = [s["session_wall_s"] for s in sessions]
    return {
        "init_len": init_len,
        "batch": batch_size,
        "n_turns": n_turns,
        "turn_add_tokens": turn_add_tokens,
        "max_tokens": max_tokens,
        "n_errors": n_mt_errors,
        "batch_wall_s": round(wall_s, 4),
        "mean_session_wall_s": round(sum(sess_walls) / max(1, len(sess_walls)), 4),
        "cold_t0_ttft_mean_s": round(sum(t0_ttfts) / max(1, len(t0_ttfts)), 4),
        "warm_ttft_mean_s": round(sum(warm_ttfts) / max(1, len(warm_ttfts)), 4),
        "warm_tpot_mean_ms": round(sum(warm_tpots) / max(1, len(warm_tpots)), 3),
        "apc_hit_rate_pct": apc_pct,
        "apc_hits_tokens": int(dh),
        "apc_queries_tokens": int(dq),
    }


async def benchmark_one_arm(
    arm_cfg: dict[str, Any],
    model: str,
    pool: list[int],
    deadline_t: float,
    arm_idx: int,
    mem_start_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    url = arm_cfg["url"]
    name = arm_cfg["name"]
    gpu = arm_cfg["gpu"]
    vram = parse_vllm_log_vram(arm_cfg.get("log", ""))
    mem_start = (mem_start_map if mem_start_map is not None else query_nvidia_smi_mem()).get(gpu)
    vram["nvidia_smi_startup_mib"] = mem_start

    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn) as session:
        # 1. Warmup (flush any Triton/FlashInfer JIT before timing)
        print(f"[{name}] GPU {gpu} warmup...", flush=True)
        for w in range(2):
            await stream_completion(
                session, url, model, make_unique_prompt(pool, 2048, 100000 + arm_idx * 10 + w), max_tokens=64
            )

        # 2. Matrix A: Cold Single-Turn Serving Sweep L in {8K, 32K, 128K, 245K} x B in {1, 8, 32}
        #    (Keep out=256 for B=1,8 and out=128 for B=32 at 128K/245K so every arm finishes fast!)
        matrix_a_spec = [
            (8192, 1, 256),
            (8192, 8, 256),
            (8192, 32, 256),
            (32768, 1, 256),
            (32768, 8, 256),
            (32768, 32, 256),
            (131072, 1, 256),
            (131072, 8, 256),
            (131072, 32, 128),
            (245760, 1, 256),
            (245760, 8, 128),
            (245760, 32, 64),
        ]
        matrix_a: list[dict[str, Any]] = []
        salt = (arm_idx + 1) * 10000
        for L, B, out_tok in matrix_a_spec:
            if time.perf_counter() > deadline_t - 90:
                print(f"[{name}] Budget cutoff before Matrix A L={L} B={B}", flush=True)
                break
            res = await run_batch_point(session, url, model, pool, L, B, out_tok, salt)
            salt += B + 5
            matrix_a.append(res)
            print(
                f"[{name}] A L={L//1024}K B={B:2d} out={out_tok:3d} | "
                f"ttft={res.get('ttft_mean_s')}s tpot={res.get('tpot_mean_ms')}ms "
                f"e2e={res.get('e2e_mean_s')}s agg={res.get('agg_out_tok_s')} tok/s",
                flush=True,
            )

        # 3. Matrix B: Realistic Single-Turn Reasoning Decode (out=2048, B=1)
        matrix_b: list[dict[str, Any]] = []
        for L in (8192, 32768, 131072):
            if time.perf_counter() > deadline_t - 45:
                break
            res = await run_batch_point(session, url, model, pool, L, 1, 2048, salt)
            salt += 10
            matrix_b.append(res)
            print(
                f"[{name}] B(reasoning out=2048) L={L//1024}K B=1 | "
                f"ttft={res.get('ttft_mean_s')}s tpot={res.get('tpot_mean_ms')}ms "
                f"e2e={res.get('e2e_mean_s')}s",
                flush=True,
            )

        # 4. Matrix C: Realistic Multi-Turn Agentic APC Reuse (5 turns, +2K obs, 512 out)
        matrix_c: list[dict[str, Any]] = []
        for init_L, B in ((65536, 1), (65536, 4), (131072, 1)):
            if time.perf_counter() > deadline_t:
                break
            res = await run_multiturn_apc(
                session,
                url,
                model,
                pool,
                init_len=init_L,
                batch_size=B,
                n_turns=5,
                turn_add_tokens=2048,
                max_tokens=512,
                salt_base=salt,
            )
            salt += 1000
            matrix_c.append(res)
            print(
                f"[{name}] C(5-turn APC) init={init_L//1024}K B={B} | "
                f"sess_wall={res.get('mean_session_wall_s')}s cold_ttft={res.get('cold_t0_ttft_mean_s')}s "
                f"warm_ttft={res.get('warm_ttft_mean_s')}s warm_tpot={res.get('warm_tpot_mean_ms')}ms "
                f"apc={res.get('apc_hit_rate_pct')}%",
                flush=True,
            )

    return {
        "name": name,
        "gpu": gpu,
        "mode": arm_cfg["mode"],
        "m": arm_cfg["m"],
        "n": arm_cfg["n"],
        "policy": arm_cfg.get("policy"),
        "vram": vram,
        "matrix_a_cold": matrix_a,
        "matrix_b_reasoning_2k": matrix_b,
        "matrix_c_multiturn_apc": matrix_c,
    }


async def main_async(args: argparse.Namespace) -> None:
    arms = json.loads(Path(args.arms_json).read_text())
    t0 = time.perf_counter()
    print(f"[bench_systems_hero] Loading real token pool from {args.data}...", flush=True)
    pool = load_real_token_pool(args.data, args.model, target_len=260_000)
    print(f"[bench_systems_hero] Token pool ready ({len(pool)} tokens) in {time.perf_counter() - t0:.1f}s", flush=True)

    mem_start_map = query_nvidia_smi_mem()
    deadline_t = time.perf_counter() + args.max_wall_s
    results = await asyncio.gather(
        *[benchmark_one_arm(arm, args.model, pool, deadline_t, idx, mem_start_map=mem_start_map) for idx, arm in enumerate(arms)]
    )
    mem_end_map = query_nvidia_smi_mem()
    for r in results:
        r["vram"]["nvidia_smi_end_mib"] = mem_end_map.get(r["gpu"])
    out = {
        "benchmark": "single_gpu_live_vllm_systems_hero",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "1x GPU per arm, 8 arms isolated on GPUs 0..7",
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "arms": {r["name"]: r for r in results},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"[bench_systems_hero] SAVED {args.output} in {out['total_wall_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="/dev/shm/inkling/data/eval_official_exact")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-wall-s", type=float, default=720.0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
