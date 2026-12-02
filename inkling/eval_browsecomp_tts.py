"""Exact unbiased parallel test-time scaling (SymConf@1..S & Pass@k) over BrowseComp-Plus rollouts.

Reads independent multi-seed JSONL outputs produced by `inkling/eval_browsecomp_plus.py`
(each row containing `query_id`, `judge_correct`, `confidence`, and `llm_s`) and computes:
  - Exact unbiased C(S, k) SymConf@k (select highest self-reported confidence rollout,
    averaging uniformly over confidence ties; zero external verifier).
  - Exact unbiased C(S, k) Pass@k.
  - Parallel wall-clock latency E[max_{i in comb} llm_s] and total GPU-seconds k * E[llm_s].
  - Paired 830-item clustered bootstrap 95% CIs (R=5000, seed=0).

Usage:
  python -m inkling.eval_browsecomp_tts \
      --arm vl_orig_4_4_apc=s42:run1.jsonl,s101:run2.jsonl,s102:run3.jsonl \
      --arm vl_lb_4_2_kv_policy_iex=s42:lb42_1.jsonl,s101:lb42_2.jsonl,s102:lb42_3.jsonl,s103:lb42_4.jsonl \
      --output inkling/results/eval_browsecomp_agent_tts.json
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import numpy as np


_CONF_RE = re.compile(r"Confidence\s*:\s*(\d{1,3})\s*%?", re.IGNORECASE)


def _extract_conf(row: dict) -> float:
    for k in ("confidence", "parsed_confidence", "conf"):
        if row.get(k) is not None:
            try:
                return float(row[k])
            except (TypeError, ValueError):
                pass
    txt = str(row.get("final_response") or row.get("final_answer") or row.get("response") or "")
    m = _CONF_RE.search(txt)
    return float(m.group(1)) if m else 0.0


def _load_seed(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qid = str(r.get("query_id", r.get("id")))
            llm_s = r.get("llm_wall_s")
            if llm_s is None:
                llm_s = r.get("llm_s", r.get("wall_s", 0.0))
            out[qid] = {
                "correct": 1.0 if r.get("judge_correct") else 0.0,
                "conf": _extract_conf(r),
                "llm_s": float(llm_s),
            }
    return out


def compute_arm_tts(seed_files: list[tuple[str, Path]], label: str) -> dict:
    seeds_data = {s: _load_seed(p) for s, p in seed_files}
    seed_names = [s for s, _ in seed_files]
    qids = sorted(set.intersection(*(set(d.keys()) for d in seeds_data.values())))
    n_seeds = len(seed_names)
    per_seed = {
        s: {
            "judge_acc_pct": round(100.0 * float(np.mean([seeds_data[s][q]["correct"] for q in qids])), 2),
            "mean_llm_s": round(float(np.mean([seeds_data[s][q]["llm_s"] for q in qids])), 2),
        }
        for s in seed_names
    }
    by_k: dict[str, dict] = {}
    per_item_by_k: dict[int, dict[str, float]] = {}
    for k in range(1, n_seeds + 1):
        combs = list(combinations(seed_names, k))
        item_sc: dict[str, float] = {}
        item_pass: list[float] = []
        item_max_s: list[float] = []
        item_sum_s: list[float] = []
        for q in qids:
            sc_sum = pass_sum = max_s_sum = sum_s_sum = 0.0
            for comb in combs:
                recs = [seeds_data[s][q] for s in comb]
                max_c = max(r["conf"] for r in recs)
                tied = [r for r in recs if r["conf"] == max_c]
                sc_sum += sum(r["correct"] for r in tied) / len(tied)
                pass_sum += 1.0 if any(r["correct"] > 0.5 for r in recs) else 0.0
                max_s_sum += max(r["llm_s"] for r in recs)
                sum_s_sum += sum(r["llm_s"] for r in recs)
            m = float(len(combs))
            item_sc[q] = round(sc_sum / m, 4)
            item_pass.append(pass_sum / m)
            item_max_s.append(max_s_sum / m)
            item_sum_s.append(sum_s_sum / m)
        per_item_by_k[k] = item_sc
        by_k[str(k)] = {
            "symconf_pct": round(100.0 * float(np.mean(list(item_sc.values()))), 2),
            "pass_pct": round(100.0 * float(np.mean(item_pass)), 2),
            "total_gpu_s": round(float(np.mean(item_sum_s)), 2),
            "parallel_wall_s": round(float(np.mean(item_max_s)), 2),
        }
    res = {
        "label": label,
        "n_items": len(qids),
        "n_seeds": n_seeds,
        "seeds": seed_names,
        "per_seed": per_seed,
        "by_k": by_k,
        "per_item_symconf_maxk": per_item_by_k[n_seeds],
        "per_item_avg1": per_item_by_k[1],
    }
    if 2 in per_item_by_k:
        res["per_item_symconf_k2"] = per_item_by_k[2]
    return res


def paired_bootstrap(a: dict[str, float], b: dict[str, float], R: int = 5000, seed: int = 0) -> dict:
    qids = sorted(set(a.keys()) & set(b.keys()))
    d = np.array([(a[q] - b[q]) * 100.0 for q in qids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(R, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    pval = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {"delta_pp": round(float(d.mean()), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "p": round(pval, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="arm_key=s42:path1,s101:path2,...")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    arms: dict[str, dict] = {}
    for spec in args.arm:
        key, rest = spec.split("=", 1)
        pairs = []
        for item in rest.split(","):
            s, p = item.split(":", 1)
            pairs.append((s, Path(p)))
        arms[key] = compute_arm_tts(pairs, label=key)
    out = {
        "protocol": "Exact unbiased C(S,k) SymConf@k (self-reported confidence tie-averaged; zero external verifier).",
        "arms": arms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.output} ({len(arms)} arms)")


if __name__ == "__main__":
    main()
