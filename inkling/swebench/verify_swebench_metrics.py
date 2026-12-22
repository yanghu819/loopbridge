#!/usr/bin/env python3
"""Independent verification script for LoopBridge SWE-bench Verified paper numbers."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def mcnemar_exact(a: dict[str, int], b: dict[str, int], ids: list[str]) -> tuple[int, int, float]:
    b_n10 = sum(1 for k in ids if a[k] == 1 and b[k] == 0)
    c_n01 = sum(1 for k in ids if a[k] == 0 and b[k] == 1)
    m = b_n10 + c_n01
    if m == 0:
        return b_n10, c_n01, 1.0
    k = min(b_n10, c_n01)
    p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m))
    return b_n10, c_n01, p


def load_per_item_csvs(paths: list[Path]) -> dict[str, dict[str, dict[str, Any]]]:
    by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for p in paths:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                arm = row["arm"]
                iid = row["instance_id"]
                by_arm.setdefault(arm, {})[iid] = {
                    "instance_id": iid,
                    "in_dev50": row["in_dev50"].lower() == "true",
                    "arm": arm,
                    "seed": int(row["seed"]),
                    "resolved": int(row["resolved"]),
                    "status": row["status"],
                    "steps": int(row["steps"]),
                    "input_tokens": int(row["input_tokens"]) if row["input_tokens"] not in ("", "None", "null") else None,
                    "output_tokens": int(row["output_tokens"]),
                    "max_prompt_tokens": int(row["max_prompt_tokens"]),
                    "llm_seconds": float(row["llm_seconds"]),
                }
    return by_arm


def verify_all(csv_paths: list[Path], dev50_path: Path) -> dict[str, Any]:
    dev50 = set(json.loads(dev50_path.read_text(encoding="utf-8"))["instance_ids"])
    by_arm = load_per_item_csvs(csv_paths)
    expected_arms = [
        "orig_4_4", "orig_3_3", "orig_2_2", "orig_1_1",
        "distilled_1_1_35m", "lb_4_1_stage1",
        "lb_4_1_stage2_s42", "lb_4_1_stage2_s43", "lb_4_1_stage2_s44",
    ]
    for arm in expected_arms:
        assert arm in by_arm and len(by_arm[arm]) == 500, f"Missing/incomplete arm {arm}"

    all_ids = sorted(by_arm["orig_4_4"].keys())
    blind_ids = sorted(set(all_ids) - dev50)
    assert len(all_ids) == 500 and len(blind_ids) == 450

    def summarize(arm: str, ids: list[str]) -> dict[str, Any]:
        rows = [by_arm[arm][k] for k in ids]
        n = len(rows)
        res = sum(r["resolved"] for r in rows)
        m_llm = mean(r["llm_seconds"] for r in rows)
        m_out = mean(r["output_tokens"] for r in rows)
        m_stp = mean(r["steps"] for r in rows)
        tps = sum(r["output_tokens"] for r in rows) / sum(r["llm_seconds"] for r in rows)
        cost_solved = m_llm / (res / n)
        return {
            "n": n, "resolved": res, "resolved_pct": round(100.0 * res / n, 2),
            "mean_llm_s": round(m_llm, 2), "cost_per_solved_s": round(cost_solved, 2),
            "mean_steps": round(m_stp, 2), "mean_output_tokens": round(m_out, 1),
            "agg_tps": round(tps, 2),
        }

    full500 = {a: summarize(a, all_ids) for a in expected_arms}
    blind450 = {a: summarize(a, blind_ids) for a in expected_arms}

    s3_arms = ["lb_4_1_stage2_s42", "lb_4_1_stage2_s43", "lb_4_1_stage2_s44"]
    s3_res = [100.0 * sum(by_arm[a][k]["resolved"] for k in all_ids) / 500.0 for a in s3_arms]
    s3_llm = [mean(by_arm[a][k]["llm_seconds"] for k in all_ids) for a in s3_arms]
    s3_cost = [l / (r / 100.0) for l, r in zip(s3_llm, s3_res)]

    bucket_defs = [
        ("<32K", 0, 32768),
        ("32-64K", 32768, 65536),
        ("64-128K", 65536, 131072),
        ("<128K", 0, 131072),
        (">=128K", 131072, 10**9),
    ]
    buckets = {}
    for bname, lo, hi in bucket_defs:
        bids = [k for k in all_ids if lo <= by_arm["orig_4_4"][k]["max_prompt_tokens"] < hi]
        buckets[bname] = {
            "n": len(bids),
            "resolved_pct": {
                a: round(100.0 * sum(by_arm[a][k]["resolved"] for k in bids) / len(bids), 2)
                for a in expected_arms
            },
        }

    canon7 = [
        "orig_4_4", "orig_3_3", "orig_2_2", "orig_1_1",
        "distilled_1_1_35m", "lb_4_1_stage1", "lb_4_1_stage2_s42",
    ]
    common_ids = sorted(
        set.intersection(*[{k for k in all_ids if by_arm[a][k]["resolved"] == 1} for a in canon7])
    )
    assert len(common_ids) == 239, f"Expected 239 common solved, got {len(common_ids)}"
    common239 = {a: summarize(a, common_ids) for a in canon7}

    pairs16 = [
        ("orig_4_4", "distilled_1_1_35m"),
        ("orig_3_3", "distilled_1_1_35m"),
        ("orig_2_2", "distilled_1_1_35m"),
        ("distilled_1_1_35m", "orig_1_1"),
        ("lb_4_1_stage1", "distilled_1_1_35m"),
        ("lb_4_1_stage2_s42", "distilled_1_1_35m"),
        ("lb_4_1_stage2_s43", "distilled_1_1_35m"),
        ("lb_4_1_stage2_s44", "distilled_1_1_35m"),
    ]
    holm_table = []
    for split, ids in [("full500", all_ids), ("blind450", blind_ids)]:
        for a, b in pairs16:
            amap = {k: by_arm[a][k]["resolved"] for k in ids}
            bmap = {k: by_arm[b][k]["resolved"] for k in ids}
            n10, n01, p = mcnemar_exact(amap, bmap, ids)
            holm_table.append({
                "split": split, "arm_a": a, "arm_b": b,
                "b_n10": n10, "c_n01": n01, "mcnemar_p": p,
            })
    order = sorted(range(len(holm_table)), key=lambda i: holm_table[i]["mcnemar_p"])
    rmax = 0.0
    for rnk, idx in enumerate(order):
        adj = min(1.0, holm_table[idx]["mcnemar_p"] * (len(holm_table) - rnk))
        rmax = max(rmax, adj)
        holm_table[idx]["p_adj_holm16"] = rmax

    return {
        "full500": full500,
        "blind450": blind450,
        "seed3_full500": {
            "resolved_pct_mean": round(mean(s3_res), 2),
            "resolved_pct_sd": round(stdev(s3_res), 2),
            "llm_s_mean": round(mean(s3_llm), 2),
            "llm_s_sd": round(stdev(s3_llm), 2),
            "cost_per_solved_mean": round(mean(s3_cost), 2),
            "cost_per_solved_sd": round(stdev(s3_cost), 2),
        },
        "exog_buckets": buckets,
        "common239_n": len(common_ids),
        "common239": common239,
        "holm16_max_padj": max(r["p_adj_holm16"] for r in holm_table),
        "holm16": holm_table,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SWE-bench Verified paper numbers from CSV exports.")
    ap.add_argument("--csv", type=Path, nargs="+", required=True)
    ap.add_argument("--dev50", type=Path, required=True)
    args = ap.parse_args()
    out = verify_all(args.csv, args.dev50)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
