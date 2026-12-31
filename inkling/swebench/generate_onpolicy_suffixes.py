"""Generate 100% ON-POLICY TML-d24-varloop 4/4 suffixes on decontaminated multi-turn coding prefixes.

Why this exists (Scientific insight from Agent-v9 v1 KILL)
----------------------------------------------------------
Distilling LoopBridge via Generalized JSD on OFF-POLICY ZGCM-1.5 suffixes (from an external model
family, where frozen Inkling-2 4/4 teacher_ce = 0.53-0.66) degraded SWE-bench Verified Dev-50 by -4.0 pp below Stage-1 (70.0% vs 74.0%; -10.0 pp below Stage-2 80.0%).
Instead, this script keeps ONLY the decontaminated multi-turn prefixes (4K-48K tokens, bit-exact
Inkling-2 `"args"` tool JSON) and rolls out fresh suffixes from the frozen `Original 4/4` teacher
itself (100% on-policy, exact vLLM `token_ids`), then mixes 50/50 with general on-policy `v8-hybrid`
rows for warm-start continual distillation (`Agent-v10`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import threading
import time
import urllib.request
from typing import Any


def _post_onpolicy(
    base_url: str,
    model: str,
    prefix_ids: list[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[list[int], str]:
    payload = {
        "model": model,
        "prompt": prefix_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "return_token_ids": True,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    return list(ch["token_ids"]), str(ch.get("finish_reason") or "")


def filter_onpolicy_suffix(
    gen_ids: list[int],
    finish_reason: str,
    *,
    min_tokens: int = 64,
    max_tokens: int = 2048,
) -> list[int] | None:
    """Keep clean on-policy continuations (trimming to max_tokens; rejecting empty/tiny outputs)."""
    if not gen_ids or len(gen_ids) < min_tokens:
        return None
    # Accept normal EOS (`stop`) or clean long thinking/tool continuation (`length` up to max_tokens)
    if finish_reason not in ("stop", "eos", "length", ""):
        return None
    return gen_ids[:max_tokens]


def build_balanced_mix(
    agentic_rows: list[dict[str, Any]],
    general_rows: list[dict[str, Any]],
    *,
    target_general_tokens: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Interleave 100% on-policy multi-turn agentic rows with general on-policy v8-hybrid rows."""
    rng = random.Random(seed)
    gen_pool = list(general_rows)
    rng.shuffle(gen_pool)
    selected_gen: list[dict[str, Any]] = []
    gen_toks = 0
    for row in gen_pool:
        if gen_toks >= target_general_tokens:
            break
        selected_gen.append(row)
        gen_toks += len(row["suffix_ids"])
    combined = list(agentic_rows) + selected_gen
    rng.shuffle(combined)
    return combined


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 100% on-policy 4/4 multi-turn SWE distillation dataset.")
    ap.add_argument("--source-jsonl", type=Path, required=True, help="Bit-exact mix_agentic_v9b/train.jsonl")
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--swebench-jsonl", type=Path, default=None, help="Optional SWE-bench Verified JSONL for full-prefix decontamination audit")
    ap.add_argument("--urls", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--target-agentic-tokens", type=int, default=6_500_000)
    ap.add_argument("--general-ratio", type=float, default=1.0, help="General on-policy tokens per agentic token (1.0 = 50/50)")
    ap.add_argument("--min-prefix-tokens", type=int, default=4096)
    ap.add_argument("--max-prefix-tokens", type=int, default=49152)
    ap.add_argument("--max-suffix-tokens", type=int, default=2048)
    ap.add_argument("--min-suffix-tokens", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=31847)
    args = ap.parse_args()

    deepswe_cands: list[dict[str, Any]] = []
    other_agentic_cands: list[dict[str, Any]] = []
    general_rows: list[dict[str, Any]] = []
    with args.source_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            pillar = str(rec.get("pillar") or rec.get("source") or "")
            if pillar.startswith("agentic_"):
                plen = len(rec["prefix_ids"])
                if args.min_prefix_tokens <= plen <= args.max_prefix_tokens:
                    if pillar == "agentic_deepswe":
                        deepswe_cands.append(rec)
                    else:
                        other_agentic_cands.append(rec)
            else:
                general_rows.append(rec)

    rng = random.Random(args.seed)
    rng.shuffle(deepswe_cands)
    rng.shuffle(other_agentic_cands)
    # Prioritize DeepSWE bash-agent prefixes first, then nl2repo + swe_atlas_qna
    agentic_candidates = deepswe_cands + other_agentic_cands

    if args.swebench_jsonl is not None and args.swebench_jsonl.exists():
        from transformers import AutoTokenizer
        try:
            from inkling.swebench.build_agentic_data import (
                check_text_contamination,
                load_swebench_decontam_index,
                _normalize_text,
            )
        except ImportError:
            from build_agentic_data import (
                check_text_contamination,
                load_swebench_decontam_index,
                _normalize_text,
            )

        tok = AutoTokenizer.from_pretrained(args.model)
        didx = load_swebench_decontam_index(args.swebench_jsonl)
        clean_cands: list[dict[str, Any]] = []
        n_dropped = 0
        for rec in agentic_candidates:
            txt = _normalize_text(tok.decode(rec["prefix_ids"], skip_special_tokens=True))
            if check_text_contamination(txt, didx) is not None:
                n_dropped += 1
            else:
                clean_cands.append(rec)
        agentic_candidates = clean_cands

        clean_general: list[dict[str, Any]] = []
        n_gen_dropped = 0
        for rec in general_rows:
            full_ids = list(rec.get("prefix_ids", [])) + list(rec.get("suffix_ids", []))
            txt = _normalize_text(tok.decode(full_ids, skip_special_tokens=True))
            if check_text_contamination(txt, didx) is not None:
                n_gen_dropped += 1
            else:
                clean_general.append(rec)
        general_rows = clean_general
        print(
            f"[OnPolicyGen] Full-token decontamination dropped agentic={n_dropped}, general={n_gen_dropped} overlapping rows",
            flush=True,
        )

    print(
        f"[OnPolicyGen] Loaded {len(agentic_candidates)} multi-turn prefixes "
        f"(deepswe={len(deepswe_cands)}, other_agentic={len(other_agentic_cands)}, "
        f"{args.min_prefix_tokens}-{args.max_prefix_tokens} tok) and {len(general_rows)} general v8 rows",
        flush=True,
    )
    if not agentic_candidates:
        raise RuntimeError(f"No multi-turn agentic prefix candidates found in {args.source_jsonl}")

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    agentic_cache = args.output_jsonl.parent / "onpolicy_agentic_only.jsonl"
    existing_idx: set[int] = set()
    kept_agentic: list[dict[str, Any]] = []
    kept_toks = 0
    if agentic_cache.exists():
        with agentic_cache.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                kept_agentic.append(r)
                kept_toks += len(r["suffix_ids"])
                if "cand_idx" in r:
                    existing_idx.add(int(r["cand_idx"]))
        print(f"[OnPolicyGen] Resumed {len(kept_agentic)} cached rows ({kept_toks:,} tokens)", flush=True)

    stop_ev = threading.Event()
    if kept_toks >= args.target_agentic_tokens:
        stop_ev.set()

    lock = threading.Lock()
    url_inflight = {u: 0 for u in args.urls}
    t0 = time.perf_counter()
    attempted = 0

    def _acquire() -> str:
        with lock:
            u = min(args.urls, key=lambda x: url_inflight[x])
            url_inflight[u] += 1
            return u

    def _release(u: str) -> None:
        with lock:
            url_inflight[u] = max(0, url_inflight[u] - 1)

    def _gen_one(idx: int, rec: dict[str, Any]) -> dict[str, Any] | None:
        if stop_ev.is_set():
            return None
        u = _acquire()
        try:
            gen_ids, reason = _post_onpolicy(
                base_url=u,
                model=args.model,
                prefix_ids=rec["prefix_ids"],
                max_tokens=args.max_suffix_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + idx * 17,
            )
            clean = filter_onpolicy_suffix(
                gen_ids,
                reason,
                min_tokens=args.min_suffix_tokens,
                max_tokens=args.max_suffix_tokens,
            )
            if clean is None:
                return None
            orig_pillar = str(rec.get("pillar") or rec.get("source") or "agentic")
            return {
                "cand_idx": idx,
                "id": f"onpolicy44_{rec.get('id', idx)}",
                "pillar": f"onpolicy_{orig_pillar}",
                "prefix_ids": rec["prefix_ids"],
                "suffix_ids": clean,
                "effective_tokens": len(clean),
                "finish_reason": reason,
            }
        except Exception as exc:
            print(f"  [OnPolicyGen WARN] idx={idx}: {exc!r}", flush=True)
            return None
        finally:
            _release(u)

    if not stop_ev.is_set():
        todo = [(i, rec) for i, rec in enumerate(agentic_candidates) if i not in existing_idx]
        with agentic_cache.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            it = iter(todo)
            inflight = {}
            for _ in range(min(args.concurrency * 2, len(todo))):
                nxt = next(it, None)
                if nxt is None:
                    break
                inflight[ex.submit(_gen_one, nxt[0], nxt[1])] = nxt[0]

            while inflight:
                done_fut = next(as_completed(inflight))
                inflight.pop(done_fut)
                res = done_fut.result()
                attempted += 1
                if res is not None:
                    kept_agentic.append(res)
                    kept_toks += len(res["suffix_ids"])
                    fout.write(json.dumps(res) + "\n")
                    fout.flush()
                    if kept_toks >= args.target_agentic_tokens:
                        stop_ev.set()
                if attempted % 100 == 0 or stop_ev.is_set():
                    dt = max(1e-3, time.perf_counter() - t0)
                    print(
                        f"  [OnPolicyGen] kept={len(kept_agentic)}/{attempted} "
                        f"toks={kept_toks:,}/{args.target_agentic_tokens:,} "
                        f"({kept_toks / dt:.0f} tok/s)",
                        flush=True,
                    )
                if not stop_ev.is_set():
                    nxt = next(it, None)
                    if nxt is not None:
                        inflight[ex.submit(_gen_one, nxt[0], nxt[1])] = nxt[0]

    target_gen_toks = int(round(kept_toks * args.general_ratio))
    mixed = build_balanced_mix(kept_agentic, general_rows, target_general_tokens=target_gen_toks, seed=args.seed)
    tmp_out = args.output_jsonl.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as fout:
        for j, r in enumerate(mixed):
            clean_r = {
                "id": str(r.get("id", f"row_{j}")),
                "pillar": str(r.get("pillar") or r.get("source") or "general"),
                "prefix_ids": r["prefix_ids"],
                "suffix_ids": r["suffix_ids"],
                "effective_tokens": int(r.get("effective_tokens") or len(r["suffix_ids"])),
            }
            fout.write(json.dumps(clean_r) + "\n")
    tmp_out.replace(args.output_jsonl)

    tot_toks = sum(len(r["suffix_ids"]) for r in mixed)
    ag_toks = sum(len(r["suffix_ids"]) for r in kept_agentic)
    gen_toks = tot_toks - ag_toks
    stats = {
        "output": str(args.output_jsonl),
        "total_rows": len(mixed),
        "agentic_rows": len(kept_agentic),
        "general_rows": len(mixed) - len(kept_agentic),
        "agentic_tokens": ag_toks,
        "general_tokens": gen_toks,
        "total_tokens": tot_toks,
    }
    (args.output_jsonl.parent / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[OnPolicyGen DONE] {json.dumps(stats, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
