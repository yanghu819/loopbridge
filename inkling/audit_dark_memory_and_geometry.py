"""Reproducible forensic audits for Inkling-2 dark-memory CV, KV-map geometry, and decontamination.

Subcommands:
  dark_memory  Run 2-fold split-half cross-validation (`{s0,s1}` vs `{s2,s3}`) directly from
               committed `inkling/results/eval_official_exact_avg4.json` (CPU-only, no downloads).
  kv_geometry  Compute SVD, condition number, scaled orthogonality error, top-16 energy, and
               cross-pass energy invariants on any released LoopBridge KV-map `.pt` checkpoint.
  decontam     Audit exact 20-token-ID and 13-gram word overlap between a training JSONL and
               evaluation benchmark JSONLs.

Usage:
  python3 inkling/audit_dark_memory_and_geometry.py dark_memory
  python3 inkling/audit_dark_memory_and_geometry.py kv_geometry --checkpoint path/to/checkpoint-12m.pt
  python3 inkling/audit_dark_memory_and_geometry.py decontam --train train.jsonl --eval-dir eval_official_exact/
"""

from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
import json
import math
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AVG4 = REPO_ROOT / "inkling" / "results" / "eval_official_exact_avg4.json"

BENCH_5 = (
    "gpqa_diamond_high",
    "livecodebench_v6_high",
    "mrcr_8n_256k_512k",
    "graphwalks_bfs_256k",
    "longbench_v2_1m",
)
BENCH_PURE4 = BENCH_5[:4]

DARK_MEMORY_ARMS = (
    "vl_native_4_4",
    "vl_native_2_2",
    "vl_kvonly_2_2_t4_12m",
    "vl_kvonly_2_2_nosynth_12m",
    "vl_distilled_2_2_t4_12m",
    "vl_tf_4_2_tail",
    "vl_lb_4_2_kvonly_nosynth_12m",
    "vl_tf_4_2_anchored",
    "vl_procrustes_4_2",
    "vl_crossridge_4_2",
    "vl_lb_4_2_kvonly_12m",
    "vl_lb_4_2_lora64_t4_12m",
    "vl_lb_4_2_onpolicy_24m",
)


def _split_item_seed(raw_id: str) -> tuple[str, str]:
    base, sep, seed = raw_id.rpartition("#")
    if not sep:
        raise ValueError(f"Expected '<item_id>#s<k>' format, got {raw_id!r}")
    return base, seed


def compute_dark_memory_cv(ea4: dict, benches: tuple[str, ...] = BENCH_5) -> dict:
    """2-fold split-half CV across disjoint seed halves `{s0,s1}` vs `{s2,s3}`.

    On each fold, an item is selected as "depth-dark" iff on the selection half
    mean(Orig 4/4) >= 0.75 and mean(Orig 2/2) < 0.50, then every arm is scored
    strictly on the held-out half (guarding against regression-to-the-mean).
    """
    folds = (({"s0", "s1"}, {"s2", "s3"}), ({"s2", "s3"}, {"s0", "s1"}))
    # arm -> bench -> base_id -> seed -> score
    parsed: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for arm in DARK_MEMORY_ARMS:
        if arm not in ea4:
            continue
        parsed[arm] = {}
        for bk in benches:
            by_base: dict[str, dict[str, float]] = defaultdict(dict)
            for row in ea4[arm][bk]["items"]:
                base, seed = _split_item_seed(row["id"])
                by_base[base][seed] = float(row["score"])
            parsed[arm][bk] = by_base

    selected: list[tuple[str, str, set[str]]] = []
    for bk in benches:
        common = sorted(set(parsed["vl_native_4_4"][bk]) & set(parsed["vl_native_2_2"][bk]))
        for sel_seeds, eval_seeds in folds:
            for base in common:
                s44 = parsed["vl_native_4_4"][bk][base]
                s22 = parsed["vl_native_2_2"][bk][base]
                if not (sel_seeds <= s44.keys() and sel_seeds <= s22.keys()):
                    continue
                m44 = sum(s44[s] for s in sel_seeds) / len(sel_seeds)
                m22 = sum(s22[s] for s in sel_seeds) / len(sel_seeds)
                if m44 >= 0.75 and m22 < 0.50:
                    selected.append((bk, base, eval_seeds))

    n_folds = len(selected)
    raw_acc: dict[str, float] = {}
    for arm, by_b in parsed.items():
        vals = []
        for bk, base, eval_seeds in selected:
            sd = by_b[bk][base]
            vals.append(sum(sd[s] for s in eval_seeds) / len(eval_seeds))
        raw_acc[arm] = 100.0 * sum(vals) / max(1, len(vals))

    base_22 = raw_acc["vl_native_2_2"]
    base_44 = raw_acc["vl_native_4_4"]
    denom = max(1e-9, base_44 - base_22)
    recovery = {arm: 100.0 * (acc - base_22) / denom for arm, acc in raw_acc.items()}
    delta_pp = {arm: acc - base_22 for arm, acc in raw_acc.items()}
    return {
        "n_item_folds": n_folds,
        "benches": list(benches),
        "heldout_acc_pct": {k: round(v, 3) for k, v in raw_acc.items()},
        "delta_vs_orig22_pp": {k: round(v, 3) for k, v in delta_pp.items()},
        "gap_recovery_pct": {k: round(v, 3) for k, v in recovery.items()},
    }


def cmd_dark_memory(args: argparse.Namespace) -> None:
    ea4 = json.loads(args.avg4.read_text())
    res_5 = compute_dark_memory_cv(ea4, BENCH_5)
    res_4 = compute_dark_memory_cv(ea4, BENCH_PURE4)
    print(json.dumps({"all_5_bench": res_5, "pure_4": res_4}, indent=2))


def cmd_kv_geometry(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("trainable_state", ckpt)
    cfg = ckpt.get("system_config", {})
    pairing = cfg.get("pass_pairing", args.pass_pairing)
    m = int(args.m or cfg.get("teacher_passes", 4))
    max_m = int(cfg.get("max_prefill_passes", max(m, 4)))

    # Inspect loop KV maps: shape [n, n_loop_layers, max_m, H, D, D]
    report: dict[str, dict] = {}
    for key_name in sorted(state):
        if not (key_name.startswith("kv_maps.k_loop.") or key_name.startswith("kv_maps.v_loop.")):
            continue
        t = state[key_name].float().numpy()  # [n, n_loop, max_m, H, D, D]
        n, _n_loop, slots, _h_dim, d, _ = t.shape
        slot_offset = max_m - m
        if pairing == "anchored":
            paired = [0] + [m - n + k for k in range(1, n)] if n > 1 else [m - 1]
        else:
            paired = [m - n + k for k in range(n)]
        aligned_slots = [
            0 if (pairing == "anchored" and m < max_m and j == 0) else (slot_offset + j)
            for j in paired
        ]

        eye = np.eye(d, dtype=np.float64)
        med_s_list, cond_list, orth_err_list, top16_list = [], [], [], []
        diag_e = 0.0
        off_e = 0.0
        per_pass_stats: dict[str, dict] = {}
        for kp in range(n):
            ps_aligned = aligned_slots[kp]
            for ps in range(slots):
                blk = t[kp, :, ps]  # [n_loop, H, D, D]
                e = float(np.sum(blk.astype(np.float64) ** 2))
                if ps == ps_aligned:
                    diag_e += e
                else:
                    off_e += e
                w_mats = blk.reshape(-1, d, d).astype(np.float64)
                if ps == ps_aligned:
                    w_full = w_mats + eye[None, :, :]
                else:
                    w_full = w_mats
                per_pass_stats[f"kp{kp}_ps{ps}"] = {
                    "aligned": ps == ps_aligned,
                    "mean_delta_frob": round(float(np.mean(np.linalg.norm(w_mats, axis=(1, 2)))), 4),
                    "mean_w_frob": round(float(np.mean(np.linalg.norm(w_full, axis=(1, 2)))), 4),
                    "mean_w_diag": round(float(np.mean(np.diagonal(w_full, axis1=1, axis2=2))), 4),
                }
                if ps == ps_aligned:
                    for mat, dmat in zip(w_full, w_mats):
                        sv = np.linalg.svd(mat, compute_uv=False)
                        s_med = float(np.median(sv))
                        med_s_list.append(s_med)
                        cond_list.append(float(sv[0] / max(sv[-1], 1e-12)))
                        gram = (mat.T @ mat) / max(s_med * s_med, 1e-12)
                        orth_err_list.append(float(np.linalg.norm(gram - eye, "fro") / math.sqrt(d)))
                        dsv = np.linalg.svd(dmat, compute_uv=False)
                        tot_de = float(np.sum(dsv * dsv))
                        if tot_de > 1e-12:
                            top16_list.append(float(np.sum(dsv[:16] ** 2) / tot_de))

        tot_e = max(diag_e + off_e, 1e-12)
        report[key_name] = {
            "shape": list(t.shape),
            "median_singular_value": round(float(np.median(med_s_list)), 5) if med_s_list else None,
            "median_condition_number": round(float(np.median(cond_list)), 4) if cond_list else None,
            "median_scaled_orth_err": round(float(np.median(orth_err_list)), 5) if orth_err_list else None,
            "max_scaled_orth_err": round(float(np.max(orth_err_list)), 5) if orth_err_list else None,
            "mean_top16_delta_energy_pct": round(100.0 * float(np.mean(top16_list)), 2) if top16_list else None,
            "offdiag_cross_pass_energy_pct": round(100.0 * off_e / tot_e, 2),
            "per_pass": per_pass_stats,
        }
    print(json.dumps({"checkpoint": str(args.checkpoint), "pairing": pairing, "m": m, "maps": report}, indent=2))


_WORD_RE = re.compile(r"[a-z0-9]+")


def _tok20_bytes(ids: list[int]) -> list[bytes]:
    if len(ids) < 20:
        return []
    arr = array("I", ids)
    mv = memoryview(arr).cast("B")
    return [mv[i * 4 : (i + 20) * 4].tobytes() for i in range(len(ids) - 19)]


def cmd_decontam(args: argparse.Namespace) -> None:
    eval_files = sorted(args.eval_dir.glob("*.jsonl"))
    if not eval_files:
        raise FileNotFoundError(f"No *.jsonl evaluation files found in {args.eval_dir}")
    tok = None
    if args.model_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)

    # Pass 1: index training corpus (~11M-24M tokens) using exact 80-byte uint32 windows so
    # multi-hundred-million-token evaluation sets stream item-by-item in bounded memory.
    train_tok20_all: set[bytes] = set()
    train_13g_all: set[str] = set()
    n_rows = 0
    missing_train_text = 0
    with args.train.open(encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            n_rows += 1
            pids = r.get("prefix_ids") or r.get("prompt_ids") or []
            sids = r.get("suffix_ids") or []
            full_ids = list(pids) + list(sids)
            if len(full_ids) >= 20:
                train_tok20_all.update(_tok20_bytes(full_ids))
            t_parts: list[str] = []
            for k in ("prompt_text", "completion", "response", "text"):
                val = r.get(k)
                if isinstance(val, str) and val:
                    t_parts.append(val)
            if full_ids:
                if tok is not None:
                    t_parts.append(tok.decode(full_ids, skip_special_tokens=True))
                elif not t_parts or (sids and not (r.get("completion") or r.get("response"))):
                    missing_train_text += 1
            txt = "\n".join(t_parts)
            ws = _WORD_RE.findall(txt.lower())
            for i in range(len(ws) - 12):
                train_13g_all.add(" ".join(ws[i : i + 13]))
    if missing_train_text and tok is None:
        raise ValueError(
            f"{missing_train_text} training rows have undecoded prefix/suffix token IDs and require --model-path for full 13-gram auditing."
        )

    # Pass 2: stream evaluation files one item at a time and record per-benchmark item hits.
    matched_tok20_shingles: set[bytes] = set()
    matched_13g_shingles: set[str] = set()
    eval_items_by_file: dict[str, dict] = {}
    missing_eval_text = 0
    for fp in eval_files:
        seen_ids: list[str] = []
        seen_set: set[str] = set()
        tok20_ids: set[str] = set()
        w13_ids: set[str] = set()
        with fp.open(encoding="utf-8", errors="ignore") as fh:
            for idx_line, line in enumerate(fh):
                if not line.strip():
                    continue
                r = json.loads(line)
                item_id = str(r.get("id") or r.get("question_id") or r.get("_id") or f"{fp.stem}/{idx_line}").split("#")[0]
                if item_id not in seen_set:
                    seen_set.add(item_id)
                    seen_ids.append(item_id)
                pids = r.get("prompt_ids") or r.get("prefix_ids")
                pids_list = list(pids) if isinstance(pids, list) else []
                if len(pids_list) >= 20 and train_tok20_all:
                    item_t20 = [w for w in _tok20_bytes(pids_list) if w in train_tok20_all]
                    if item_t20:
                        tok20_ids.add(item_id)
                        matched_tok20_shingles.update(item_t20)
                parts: list[str] = []
                for k in ("prompt_text", "question", "problem", "input", "context"):
                    val = r.get(k)
                    if isinstance(val, str) and val:
                        parts.append(val)
                msgs = r.get("messages")
                if isinstance(msgs, list):
                    for m in msgs:
                        if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"]:
                            parts.append(m["content"])
                if pids_list:
                    if tok is not None:
                        parts.append(tok.decode(pids_list, skip_special_tokens=True))
                    elif not parts:
                        missing_eval_text += 1
                txt = "\n".join(parts)
                ws = _WORD_RE.findall(txt.lower())
                if len(ws) >= 13 and train_13g_all:
                    item_w13 = [
                        g for i in range(len(ws) - 12)
                        if (g := " ".join(ws[i : i + 13])) in train_13g_all
                    ]
                    if item_w13:
                        w13_ids.add(item_id)
                        matched_13g_shingles.update(item_w13)
        eval_items_by_file[fp.name] = {
            "n_items": len(seen_ids),
            "matched_20tok_items": len(tok20_ids),
            "unmatched_20tok_items": len(seen_ids) - len(tok20_ids),
            "matched_20tok_ids": sorted(tok20_ids),
            "matched_13gram_items": len(w13_ids),
            "unmatched_13gram_items": len(seen_ids) - len(w13_ids),
            "matched_13gram_ids": sorted(w13_ids),
        }
    if missing_eval_text and tok is None:
        raise ValueError(
            f"{missing_eval_text} eval rows lack plain-text fields and require --model-path to decode token IDs for 13-gram auditing."
        )

    # Pass 3: count training rows containing at least one matched eval shingle.
    hits_tok20 = 0
    hits_13g = 0
    if matched_tok20_shingles or matched_13g_shingles:
        with args.train.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                pids = r.get("prefix_ids") or r.get("prompt_ids") or []
                sids = r.get("suffix_ids") or []
                full_ids = list(pids) + list(sids)
                if matched_tok20_shingles and len(full_ids) >= 20:
                    if any(w in matched_tok20_shingles for w in _tok20_bytes(full_ids)):
                        hits_tok20 += 1
                if matched_13g_shingles:
                    t_parts = [r[k] for k in ("prompt_text", "completion", "response", "text") if isinstance(r.get(k), str) and r[k]]
                    if full_ids and tok is not None:
                        t_parts.append(tok.decode(full_ids, skip_special_tokens=True))
                    ws = _WORD_RE.findall("\n".join(t_parts).lower())
                    if len(ws) >= 13 and any(" ".join(ws[i : i + 13]) in matched_13g_shingles for i in range(len(ws) - 12)):
                        hits_13g += 1

    print(
        json.dumps(
            {
                "train": str(args.train),
                "eval_files": [p.name for p in eval_files],
                "train_rows": n_rows,
                "train_20tok_shingles": len(train_tok20_all),
                "train_13gram_shingles": len(train_13g_all),
                "matched_20tok_shingles": len(matched_tok20_shingles),
                "matched_13gram_shingles": len(matched_13g_shingles),
                "rows_with_20tok_overlap": hits_tok20,
                "rows_with_13gram_overlap": hits_13g,
                "eval_items_by_file": eval_items_by_file,
            },
            indent=2,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dm = sub.add_parser("dark_memory", help="Reproduce 2-fold split-half dark-memory CV from eval_official_exact_avg4.json")
    p_dm.add_argument("--avg4", type=Path, default=DEFAULT_AVG4)

    p_geo = sub.add_parser("kv_geometry", help="Inspect SVD, orthogonality, and cross-pass energy of a KV-map checkpoint")
    p_geo.add_argument("--checkpoint", type=Path, required=True)
    p_geo.add_argument("--m", type=int, default=0)
    p_geo.add_argument("--pass-pairing", choices=("anchored", "tail"), default="anchored")

    p_dec = sub.add_parser("decontam", help="Audit 20-token-ID and 13-gram overlap between train JSONL and eval JSONLs")
    p_dec.add_argument("--train", type=Path, required=True)
    p_dec.add_argument("--eval-dir", type=Path, required=True)
    p_dec.add_argument("--model-path", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "dark_memory":
        cmd_dark_memory(args)
    elif args.cmd == "kv_geometry":
        cmd_kv_geometry(args)
    else:
        cmd_decontam(args)


if __name__ == "__main__":
    main()
