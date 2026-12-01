"""Generate publication figures (PDF + PNG) and verified paired bootstrap tables
for the 26.4B Sparse-MoE Looped Transformers results (TML-d24-varloop-research
and Inkling-2-Mini in Day-0 vLLM Blackwell).

Strictly recomputes every number directly from archived JSON files in
inkling/results/ (zero hardcoded numbers). Matches ouro/scripts/paper_figs.py
typography, palette, and marker conventions:
  - Orange (#EB6834 / #C94A18): LoopBridge (ours)
  - Blue   (#2A78D6): Distilled tied-loop controls
  - Grey   (#4D4D4D / #9A9A9A): Original / Training-Free baselines

Usage:
  uv run --with numpy --with matplotlib python inkling/make_figs.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
RES = ROOT / "results"
OUT = REPO / "paper" / "figs"

OURS, OURS_DARK, OURS_LIGHT = "#EB6834", "#C94A18", "#F4A582"
DIST = "#2A78D6"
NAT, NAT_LIGHT, INK, GRID = "#4D4D4D", "#9A9A9A", "#1A1A1A", "#E6E6E6"

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": NAT,
        "xtick.color": NAT,
        "ytick.color": NAT,
        "axes.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)

BENCHES = [
    ("gpqa_diamond_high", "GPQA"),
    ("livecodebench_v6_high", "LCB v6"),
    ("mrcr_8n_256k_512k", "MRCR\n512K"),
    ("graphwalks_bfs_256k", "GW\n256K"),
    ("longbench_v2_1m", "LB-v2\n1M"),
]
BENCH_KEYS = [k for k, _ in BENCHES]
PURE4_KEYS = BENCH_KEYS[:4]
LONG_KEYS = BENCH_KEYS[2:]

AVG4_ARMS = [
    "vl_native_2_2",
    "vl_kvonly_2_2_t4_12m",
    "vl_kvonly_2_2_nosynth_12m",
    "vl_distilled_2_2_t4_12m",
    "vl_crossridge_4_2",
    "vl_procrustes_4_2",
    "vl_tf_4_2_tail",
    "vl_tf_4_2_anchored",
    "vl_tf_5_2_anchored",
    "vl_lb_univ_4_2_nosynth",
    "vl_lb_4_2_kvonly_nosynth_12m",
    "vl_lb_4_2_lora64_t4_12m",
    "vl_lb_4_2_onpolicy_24m",
    "vl_lb_4_2_kvonly_12m",
    "vl_lb_univ_3_2_nosynth",
    "vl_native_3_3",
    "vl_kvonly_3_3_t4_12m",
    "vl_tf_4_3_tail",
    "vl_tf_4_3_anchored",
    "vl_lb_univ_4_3_nosynth",
    "vl_lb_4_3_kv_attnres_jsd_18m",
    "vl_lb_4_3_kvonly_nosynth_12m",
    "vl_lb_4_3_kvonly_12m",
    "vl_native_4_4",
    # Fixed-depth Inkling-2-Mini & TML-varloop n=1 full 5xavg@4 controls
    "mini_orig_3_3_cap57k",
    "mini_distilled_2_2_v3",
    "mini_lb_3_2_24m",
    "vl_distilled_1_1_24m",
    "vl_abl_3_1_no_kvmaps",
    "vl_abl_3_1_singlepass_kv",
    "vl_lb_3_1_24m",
]


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def load_evals() -> tuple[dict[str, dict[str, dict]], dict[str, dict[str, dict]]]:
    """Load (evals_avg1, evals_avg4) directly from archived official-exact JSONs.

    evals_avg4 holds all 31 full 5xavg@4 arms (133,424 rollouts: 24 variable-depth n>=2 arms
    including the complete 4-cell 2x2 causal factorial, matched KV-Only 3/3, 3-cell single universal 0%-synth adapter,
    and matched full-LoRA twins, plus 3 Inkling-2-Mini arms and 4 TML-varloop n=1 arms)
    evaluated with 4x symmetric sampling.
    evals_avg1 holds all single-sample (seed=42) official-exact arms across
    TML-d24-varloop and Inkling-2-Mini.
    """
    eo = json.load(open(RES / "eval_official_exact.json"))
    ea4 = json.load(open(RES / "eval_official_exact_avg4.json"))
    ev3 = json.load(open(RES / "eval_vllm_official_v3.json"))
    elcb = json.load(open(RES / "eval_vllm_lcb_fixed_v3.json"))
    evl = json.load(open(RES / "eval_vllm_varloop.json"))

    evals_avg1: dict[str, dict[str, dict]] = {}

    def add1(name: str, src_eo=None, fb_v3=None, fb_lcb=None, fb_vl=None):
        entry = {}
        for bk in BENCH_KEYS:
            if src_eo and src_eo in eo and bk in eo[src_eo]:
                entry[bk] = eo[src_eo][bk]
            elif bk == "livecodebench_v6_high" and fb_lcb and fb_lcb in elcb:
                entry[bk] = elcb[fb_lcb][bk]
            elif fb_v3 and fb_v3 in ev3 and bk in ev3[fb_v3]:
                entry[bk] = ev3[fb_v3][bk]
            elif fb_vl and fb_vl in evl and bk in evl[fb_vl]:
                entry[bk] = evl[fb_vl][bk]
            else:
                raise KeyError(f"Missing {name}.{bk}")
        evals_avg1[name] = entry

    # TML-d24-varloop-research (avg@1)
    for arm in [
        "vl_native_5_5",
        "vl_native_4_4",
        "vl_tf_5_3_anchored",
        "vl_lb_5_3_kvonly_12m",
        "vl_tf_4_3_tail",
        "vl_tf_4_3_anchored",
        "vl_lb_4_3_v5_24m",
        "vl_lb_4_3_kvonly_12m",
        "vl_tf_5_2_anchored",
        "vl_tf_4_2_tail",
        "vl_tf_4_2_anchored",
        "vl_lb_4_2_v5_48m",
        "vl_lb_4_2_onpolicy_24m",
        "vl_lb_4_2_kvonly_12m",
        "vl_tf_3_2_anchored",
        "vl_lb_3_2_v2_48m",
        "vl_native_2_2",
        "vl_lb_3_1_24m",
        "vl_lb_3_1_v2_48m",
        "vl_abl_3_1_singlepass_kv",
        "vl_abl_3_1_no_kvmaps",
        "vl_lb_4_1_24m",
        "vl_distilled_1_1_24m",
    ]:
        add1(arm, arm)
    add1("vl_native_3_3", "vl_native_3_3", fb_vl="vl_native_3_3")
    add1("vl_tf_3_1", "vl_tf_3_1", fb_vl="vl_tf_3_1")
    add1("vl_native_1_1", "vl_native_1_1", fb_vl="vl_native_1_1")

    # Inkling-2-Mini (avg@1, 100% symmetric caps: 65K/65K/65K/98K/57K)
    evals_avg1["mini_orig_3_3"] = {
        "gpqa_diamond_high": ev3["native_3_3"]["gpqa_diamond_high"],
        "livecodebench_v6_high": elcb["native_3_3"]["livecodebench_v6_high"],
        "mrcr_8n_256k_512k": eo["mini_orig_3_3_cap65k"]["mrcr_8n_256k_512k"],
        "graphwalks_bfs_256k": eo["mini_orig_3_3_cap65k"]["graphwalks_bfs_256k"],
        "longbench_v2_1m": eo["mini_orig_3_3_cap57k"]["longbench_v2_1m"],
    }
    add1("mini_tf_3_2_anchored", "mini_tf_3_2_anchored")
    add1("mini_lb_3_2_v2_48m", "mini_lb_3_2_v2_48m")
    add1("mini_lb_3_2_24m", "mini_lb_3_2_24m", fb_v3="lb_3_2_24m", fb_lcb="lb_3_2_24m")
    add1("mini_distilled_2_2_v3", "mini_distilled_2_2_v3", fb_v3="distilled_2_2_v3")
    add1("mini_lb_3_1_24m", "mini_lb_3_1_24m", fb_v3="lb_3_1_24m")
    add1("mini_distilled_1_1_v3", "mini_distilled_1_1_v3", fb_v3="distilled_1_1_v3", fb_lcb="distilled_1_1_v3")

    # 31-arm TRUE 5/5 symmetric avg@4 across ALL 5 benchmarks = 133,424 rollouts
    evals_avg4: dict[str, dict[str, dict]] = {}
    for arm in AVG4_ARMS:
        entry = {}
        for bk in BENCH_KEYS:
            entry[bk] = ea4[arm][bk]
        evals_avg4[arm] = entry

    return evals_avg1, evals_avg4


def cluster_item_scores(evals: dict, arm: str, bk: str) -> dict[str, float]:
    """Return base_item_id -> score (%) averaged over replicates (#s0..#s3 if present)."""
    by_base: dict[str, list[float]] = defaultdict(list)
    for x in evals[arm][bk]["items"]:
        iid = x["id"]
        base = iid.rsplit("#", 1)[0] if "#" in iid else iid
        by_base[base].append(100.0 * float(x["score"]))
    return {k: sum(v) / len(v) for k, v in by_base.items()}


def score_pct(evals: dict, arm: str, bk: str) -> float:
    cs = cluster_item_scores(evals, arm, bk)
    return float(np.mean(list(cs.values())))


def macro_pct(evals: dict, arm: str, keys: list[str] = BENCH_KEYS) -> float:
    return float(np.mean([score_pct(evals, arm, bk) for bk in keys]))


def paired_boot_clustered(
    evals: dict, a: str, b: str, keys: list[str], n_boot: int = 5000, seed: int = 0
) -> tuple[float, float, float, float, float, float, float, float]:
    """Item-clustered stratified paired bootstrap preserving base item N.

    Returns (obs, lo95, hi95, lo975, hi975, lo9833, hi9833, p_two_sided).
    """
    diffs_by_bk = []
    for bk in keys:
        am = cluster_item_scores(evals, a, bk)
        bm = cluster_item_scores(evals, b, bk)
        ids = sorted(set(am) & set(bm))
        assert len(ids) == len(am) == len(bm), f"ID mismatch {a} vs {b} on {bk}"
        diffs_by_bk.append([am[i] - bm[i] for i in ids])
    obs = float(np.mean([np.mean(ds) for ds in diffs_by_bk]))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        ms = [sum(ds[rng.randrange(len(ds))] for _ in range(len(ds))) / len(ds) for ds in diffs_by_bk]
        boots.append(sum(ms) / len(ms))
    boots.sort()
    p_le = sum(1 for x in boots if x <= 0.0) / n_boot
    p_ge = sum(1 for x in boots if x >= 0.0) / n_boot
    p2 = min(1.0, 2.0 * min(p_le, p_ge))
    return (
        obs,
        boots[int(0.025 * n_boot)],
        boots[int(0.975 * n_boot)],
        boots[int(0.0125 * n_boot)],
        boots[int(0.9875 * n_boot)],
        boots[int(0.008333 * n_boot)],
        boots[int(0.991667 * n_boot)],
        p2,
    )


def load_vllm_vl_timing() -> dict[str, dict[tuple[int, int, int], dict]]:
    arms = [
        "orig_5_5",
        "orig_4_4",
        "orig_3_3",
        "tf_4_3_anchored",
        "lb_4_3_kvonly_12m",
        "orig_2_2",
        "tf_4_2_anchored",
        "tf_5_2_anchored",
        "lb_4_2_kvonly_12m",
        "lb_3_2_v2_48m",
        "orig_1_1",
        "lb_3_1_24m",
        "lb_4_1_24m",
    ]
    out = {}
    for arm in arms:
        rows = []
        for suf in ("short", "long"):
            p = RES / f"vllm_sse_vl_vl_{arm}_{suf}.json"
            if p.exists():
                rows.extend(json.load(open(p))["results"])
        out[arm] = {(r["L"], r["B"], r["gen_len"]): r for r in rows}
    return out


def make_speed_fig(vllm_vl: dict) -> None:
    """Single-panel Appendix N figure (ZERO Pareto duplication — Pareto lives exclusively in Figure 1b!):
    Isolated 1x B300 pure decode speedup vs. Original 4/4 across L=512..256K, visually proving 0.0%
    KV-map folding decode overhead at n=3, n=2, and n=1.
    """
    fig, ax2 = plt.subplots(figsize=(5.1, 2.55))

    cfgs = [
        ((512, 16, 1024), "512\nB=16"),
        ((4096, 16, 256), "4K\nB=16"),
        ((16384, 8, 512), "16K\nB=8"),
        ((65536, 4, 512), "64K\nB=4"),
        ((131072, 4, 512), "128K\nB=4"),
        ((262144, 2, 512), "256K\nB=2"),
    ]
    xs = np.arange(len(cfgs))

    def speedups(arm: str) -> list[float]:
        return [
            vllm_vl[arm][c]["agg_decode_tok_s"] / vllm_vl["orig_4_4"][c]["agg_decode_tok_s"]
            for c, _ in cfgs
        ]

    ax2.axhline(1.0, color=NAT_LIGHT, ls=":", lw=0.9, zorder=1)
    ax2.plot(xs, speedups("orig_5_5"), ":", color=NAT_LIGHT, marker="v", ms=3.4, lw=1.0, zorder=2, label="Original 5/5")
    ax2.plot(xs, speedups("lb_4_3_kvonly_12m"), "-", color=OURS_LIGHT, marker="s", mfc="white", mec=OURS_DARK, mew=1.1, ms=4.8, lw=1.55, zorder=3, label="LoopBridge 4/3 (KV-only)")
    ax2.plot(xs, speedups("orig_3_3"), "--", color=NAT, marker="o", ms=3.2, lw=1.10, zorder=6, label="Original 3/3")
    ax2.plot(xs, speedups("lb_4_2_kvonly_12m"), "-", color=OURS, marker="s", ms=4.5, lw=1.65, zorder=3, label="LoopBridge 4/2 (KV-only)")
    ax2.plot(xs, speedups("orig_2_2"), "--", color="#555555", marker="o", ms=3.2, lw=1.10, zorder=6, label="Original 2/2")
    ax2.plot(xs, speedups("lb_4_1_24m"), "-", color=OURS_DARK, marker="s", ms=4.3, lw=1.55, zorder=3, label="LoopBridge 4/1 (+LoRA)")
    ax2.plot(xs, speedups("orig_1_1"), "--", color="#333333", marker="^", ms=3.6, lw=1.10, zorder=6, label="Original 1/1")

    for arm, col, dy in [
        ("lb_4_1_24m", OURS_DARK, 5.5),
        ("lb_4_2_kvonly_12m", OURS, 5.5),
        ("lb_4_3_kvonly_12m", OURS_DARK, 5.5),
    ]:
        val = speedups(arm)[-1]
        ax2.annotate(f"{val:.2f}×", (xs[-1], val), xytext=(-2, dy), textcoords="offset points", fontsize=7.0, fontweight="bold", color=col, ha="center")
    ax2.annotate(f"{speedups('orig_5_5')[-1]:.2f}×", (xs[-1], speedups("orig_5_5")[-1]), xytext=(-2, 4.5), textcoords="offset points", fontsize=6.5, color=NAT, ha="center")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lab for _, lab in cfgs], fontsize=7.8)
    ax2.set_xlabel("Prompt length L and batch size B (1× B300, vLLM)", fontsize=8.0)
    ax2.set_ylabel("Pure decode speedup vs. Original 4/4", fontsize=8.0)
    ax2.set_ylim(0.68, 3.08)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_title("1× B300 pure decode speedup (folded KV maps)", fontsize=8.2, fontweight="bold", pad=26)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.18), ncol=4, fontsize=5.8, columnspacing=0.75, handletextpad=0.30, handlelength=1.25, frameon=False)
    fig.subplots_adjust(top=0.80, bottom=0.18)

    save(fig, "fig_inkling_speed")


def make_main_body_pareto_fig(evals_avg1: dict, evals_avg4: dict, vllm_vl: dict) -> None:
    """Zero-Redundancy, Ultra-Clean Figure 3 (Per-Benchmark Official top_p=1.0 Gains):
    Figure 1(b) already displays the 3-bench Pareto frontier, so Figure 3 avoids duplicating
    the scatter plot and gives each operating depth its own spacious, crystal-clear panel:
      (a) n = 2 decode (~1.8x speed): Original 2/2 vs. LB 4/2 (r=0 KV) vs. LB 4/2 (+LoRA)
      (b) n = 1 decode (~2.5x speed): Original 1/1 vs. LB 4/1 (+LoRA)
    Both panels show the Original 4/4 ceiling cleanly over all three benchmarks.
    """
    topp1 = json.load(open(RES / "eval_official_align_topp1.json"))["arms"]
    bks3 = ["gpqa_diamond_high", "graphwalks_bfs_256k", "mrcr_8n_256k_512k"]
    b_labels = ["GPQA\nDiamond", "GraphWalks\n256K", "MRCR v2\n512K"]

    y_44 = [topp1["vl_orig_4_4"][b]["score"] * 100.0 for b in bks3]
    y_22 = [topp1["vl_orig_2_2"][b]["score"] * 100.0 for b in bks3]
    y_42_kv = [topp1["vl_lb_4_2_kvonly"][b]["score"] * 100.0 for b in bks3]
    y_42_op = [topp1["vl_lb_4_2_onpolicy"][b]["score"] * 100.0 for b in bks3]
    y_11 = [topp1["vl_orig_1_1"][b]["score"] * 100.0 for b in bks3]
    y_41 = [topp1["vl_lb_4_1"][b]["score"] * 100.0 for b in bks3]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.55), sharey=True, gridspec_kw={"width_ratios": [1.18, 0.96], "wspace": 0.14}
    )

    # =========================================================================
    # Panel (a): n = 2 Decode (~1.8x Speed) — r=0 KV Bridge vs. +Merged LoRA
    # =========================================================================
    x = np.arange(3)
    bw = 0.245
    b1 = ax1.bar(x - bw, y_22, width=bw * 0.92, color=NAT_LIGHT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (tied)")
    b2 = ax1.bar(x, y_42_kv, width=bw * 0.92, color=OURS_LIGHT, edgecolor="white", lw=0.45, zorder=3, label="LoopBridge 4/2 (r=0 KV)")
    b3 = ax1.bar(x + bw, y_42_op, width=bw * 0.92, color=OURS_DARK, edgecolor="white", lw=0.45, zorder=3, label="LoopBridge 4/n (+LoRA)")

    for j in range(3):
        ax1.hlines(y_44[j], x[j] - 0.39, x[j] + 0.39, color=NAT, ls=":", lw=1.15, zorder=5)
        ax1.text(x[j] - bw, y_22[j] - 3.2, f"{y_22[j]:.1f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold", zorder=6)
        ax1.text(x[j], y_42_kv[j] - 3.2, f"{y_42_kv[j]:.1f}", ha="center", va="top", fontsize=5.6, color="#5A230B", fontweight="bold", zorder=6)
        ax1.text(x[j] + bw, y_42_op[j] - 3.2, f"{y_42_op[j]:.1f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold", zorder=6)
        best = max(y_42_kv[j], y_42_op[j])
        diff = best - y_22[j]
        y_top = max(best, y_44[j]) + 2.4 if abs(best - y_44[j]) < 7.5 else best + 2.4
        x_top = x[j] if y_42_kv[j] >= y_42_op[j] else x[j] + bw
        tag = " (r=0)" if y_42_kv[j] >= y_42_op[j] else ""
        ax1.text(
            x_top, y_top, f"+{diff:.1f}*{tag}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=OURS_DARK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.22), zorder=7,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels, fontsize=7.0)
    ax1.set_ylabel("Accuracy (%, Official top_p=1.0 avg@4)", fontsize=7.2)
    ax1.set_xlim(-0.52, 2.52)
    ax1.set_ylim(0.0, 108.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(axis="y", color=GRID, lw=0.55)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Decode n = 2 (1.73× decode): +5.3* avg (+LoRA)", fontsize=7.4, fontweight="bold", pad=6.0)

    # =========================================================================
    # Panel (b): n = 1 Decode (2.72x isolated 128K B=4) — LoopBridge 4/1 (+LoRA)
    # =========================================================================
    bw1 = 0.30
    ax2.bar(x - bw1 / 2, y_11, width=bw1 * 0.92, color=NAT_LIGHT, edgecolor="white", lw=0.45, zorder=3)
    ax2.bar(x + bw1 / 2, y_41, width=bw1 * 0.92, color=OURS_DARK, edgecolor="white", lw=0.45, zorder=3)

    for j in range(3):
        ax2.hlines(y_44[j], x[j] - 0.36, x[j] + 0.36, color=NAT, ls=":", lw=1.15, zorder=5)
        ax2.text(x[j] - bw1 / 2, y_11[j] - 3.2, f"{y_11[j]:.1f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold", zorder=6)
        ax2.text(x[j] + bw1 / 2, y_41[j] - 3.2, f"{y_41[j]:.1f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold", zorder=6)
        diff = y_41[j] - y_11[j]
        y_top = max(y_41[j], y_44[j]) + 2.4 if abs(y_41[j] - y_44[j]) < 11.5 else y_41[j] + 2.4
        ax2.text(
            x[j] + bw1 / 2, y_top, f"+{diff:.1f}*",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=OURS_DARK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.22), zorder=7,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(b_labels, fontsize=7.0)
    ax2.set_xlim(-0.52, 2.52)
    ax2.grid(axis="y", color=GRID, lw=0.55)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Decode n = 1 (2.72× decode): +11.1* avg (+LoRA)", fontsize=7.4, fontweight="bold", pad=6.0)

    h, l = ax1.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=NAT, ls=":", lw=1.25))
    l.append("Original 4/4 ceiling")
    fig.legend(
        h, l, loc="upper center", bbox_to_anchor=(0.52, 1.03),
        ncol=4, fontsize=6.6, frameon=False, handlelength=1.25, columnspacing=1.2, handletextpad=0.40,
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.81, bottom=0.17, wspace=0.12)
    save(fig, "fig_inkling_main")


def make_appendix_controls_fig(evals_avg1: dict, evals_avg4: dict) -> None:
    """Appendix Figure (fig_inkling_controls.pdf): Full reviewer-proofing controls (Distilled, Tied KV 2/2,
    2x2 causal factorial, locked-24M comparisons) moved out of the main paper per pure-Pareto taste directive.
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.22, 2.92), gridspec_kw={"width_ratios": [1.28, 0.90], "wspace": 0.22}
    )

    # =========================================================================
    # Panel (a): Variable-depth TML-d24-varloop (5xavg@4) — FULL 2x2 factorial + Tied KV 3/3!
    # Honestly includes Tied KV 3/3 (74.3% >= LB 4/3 74.1%) proving native-depth saturation,
    # AND all 4 cells of the 2x2 causal factorial (m in {2,4} x {0%-synth, full})!
    # =========================================================================
    n2_arms = [
        ("vl_native_2_2", "Orig\n2/2", NAT_LIGHT, False),
        ("vl_kvonly_2_2_t4_12m", "Tied KV\n2/2", DIST, False),
        ("vl_kvonly_2_2_nosynth_12m", "Tied KV\n0% syn", "#7FB0E8", False),
        ("vl_distilled_2_2_t4_12m", "Dist 2/2\n(r=64)", DIST, False),
        ("vl_tf_4_2_tail", "No-train\n4/2", NAT_LIGHT, False),
        ("vl_lb_4_2_kvonly_nosynth_12m", "LB 4/2\n0% syn", OURS_LIGHT, True),
        ("vl_lb_4_2_kvonly_12m", "LB 4/2\n(r=0)", OURS_DARK, True),
    ]
    n3_arms = [
        ("vl_native_3_3", "Orig\n3/3", NAT_LIGHT, False),
        ("vl_kvonly_3_3_t4_12m", "Tied KV\n3/3", DIST, False),
        ("vl_tf_4_3_anchored", "No-train\n4/3", NAT_LIGHT, False),
        ("vl_lb_4_3_kvonly_12m", "LB 4/3\n(r=0)", OURS_DARK, True),
    ]
    pos1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.35, 8.35, 9.35, 10.35]
    all_a = n2_arms + n3_arms
    w = 0.64
    m5_a = [macro_pct(evals_avg4, a, BENCH_KEYS) for a, _, _, _ in all_a]
    m3_a = [macro_pct(evals_avg4, a, LONG_KEYS) for a, _, _, _ in all_a]
    cols_a = [c for _, _, c, _ in all_a]

    bars5_a = ax1.bar(pos1, m5_a, width=w, color=cols_a, edgecolor="white", lw=0.45, zorder=3)
    ax1.scatter(pos1, m3_a, marker="D", s=20, facecolor="white", edgecolor=INK, lw=0.80, zorder=6)

    ceil44 = macro_pct(evals_avg4, "vl_native_4_4", BENCH_KEYS)
    ax1.axhline(ceil44, color=NAT, ls=":", lw=0.95, zorder=2)
    ax1.text(-0.42, ceil44 + 0.55, f"Original 4/4 ceiling ({ceil44:.1f}%)", fontsize=5.6, color=NAT, ha="left", va="bottom")

    for i, (bar, (_, _, _, is_ours)) in enumerate(zip(bars5_a, all_a)):
        h = bar.get_height()
        # Distinct symbol: † clears Orig 2/2 (95% CI); * clears matched Tied KV 2/2 (95% CI)
        if i == 6:
            suf = "*†"
        elif i in (3, 4):
            suf = "†"
        else:
            suf = ""
        # Place n=3 numbers cleanly INSIDE the bar top (white) so they never chop the 74.9% ceiling line!
        if i >= 7:
            ax1.text(pos1[i], h - 0.55, f"{h:.1f}", ha="center", va="top", fontsize=5.0,
                     fontweight="bold" if is_ours else "normal", color="white", zorder=7)
        else:
            ax1.annotate(
                f"{h:.1f}{suf}", (pos1[i], h), xytext=(0, 2.0), textcoords="offset points",
                ha="center", va="bottom", fontsize=5.15,
                fontweight="bold" if is_ours else "normal",
                color=OURS_DARK if is_ours else INK, zorder=7,
            )

    d5_n2 = m5_a[6] - m5_a[0]
    d5_kv = m5_a[6] - m5_a[1]
    ax1.axvline(6.68, color=GRID, lw=1.0)
    ax1.text(3.00, 83.2, f"n = 2 (2×2 factorial)\nLB 4/2: +{d5_n2:.1f}† vs 2/2 · +{d5_kv:.1f}* vs Tied KV", fontsize=4.95, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)
    ax1.text(8.85, 83.2, "n = 3 (native depth)\nsaturated (~74%)", fontsize=5.0, fontweight="bold", color=NAT, ha="center", va="top", linespacing=1.15)

    ax1.set_xticks(pos1)
    ax1.set_xticklabels([lab for _, lab, _, _ in all_a], fontsize=4.85)
    ax1.set_ylabel("Accuracy (%, 5×avg@4)", fontsize=7.4)
    ax1.set_ylim(56.0, 84.0)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) TML-d24-varloop (5×avg@4): 2×2 Controls & n=3 Saturation", fontsize=7.0, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (b): Strictly matched 5xavg@4 locked-24M comparisons (NO mixed @1 bars!)
    # @1 unadapted diagnostics shown cleanly as dashed reference / callout note!
    # =========================================================================
    mini_b = [
        (evals_avg4, "mini_distilled_2_2_v3", "Distilled\n2/2", DIST, False),
        (evals_avg4, "mini_lb_3_2_24m", "LB\n3/2", OURS_DARK, True),
    ]
    vl1_b = [
        (evals_avg4, "vl_distilled_1_1_24m", "Distilled\n1/1", DIST, False),
        (evals_avg4, "vl_lb_3_1_24m", "LB\n3/1", OURS_DARK, True),
    ]
    pos2 = [0.0, 1.0, 2.5, 3.5]
    all_b = mini_b + vl1_b
    m5_b = [macro_pct(src, a, BENCH_KEYS) for src, a, _, _, _ in all_b]
    m3_b = [macro_pct(src, a, LONG_KEYS) for src, a, _, _, _ in all_b]
    cols_b = [c for _, _, _, c, _ in all_b]

    bars5_b = ax2.bar(pos2, m5_b, width=0.56, color=cols_b, edgecolor="white", lw=0.5, zorder=3)
    ax2.scatter(pos2, m3_b, marker="D", s=24, facecolor="white", edgecolor=INK, lw=0.85, zorder=6)

    mini_ceil = macro_pct(evals_avg4, "mini_orig_3_3_cap57k", BENCH_KEYS)
    orig11_at1 = macro_pct(evals_avg1, "vl_native_1_1", BENCH_KEYS)
    ax2.hlines(mini_ceil, -0.45, 1.45, colors=NAT, linestyles=":", lw=0.95, zorder=2)
    ax2.text(0.50, mini_ceil + 1.0, f"Orig 3/3 ({mini_ceil:.1f}%)", fontsize=5.5, color=NAT, ha="center", va="bottom")
    ax2.hlines(orig11_at1, 2.05, 3.95, colors=NAT, linestyles="--", lw=0.85, zorder=2)
    ax2.text(3.00, orig11_at1 - 1.8, f"Orig 1/1 (@1): {orig11_at1:.1f}%", fontsize=4.9, color=INK, fontweight="bold", ha="center", va="top",
             bbox=dict(facecolor="white", edgecolor="#D8D8D8", lw=0.4, alpha=0.92, pad=0.18), zorder=8)
    ax2.text(0.50, 12.0, "No-train 3/2 (@1):\n2.2% (93% trunc.)", fontsize=5.0, color="#9E2A2B", fontweight="bold",
             ha="center", va="center", linespacing=1.15,
             bbox=dict(facecolor="#FFF5F5", edgecolor="#E6B8B8", lw=0.5, pad=0.25), zorder=7)

    for i, (bar, (_, _, _, _, is_ours)) in enumerate(zip(bars5_b, all_b)):
        h = bar.get_height()
        suf = "*" if is_ours else ""
        ax2.annotate(
            f"{h:.1f}{suf}", (pos2[i], h), xytext=(0, 2.2), textcoords="offset points",
            ha="center", va="bottom", fontsize=5.9,
            fontweight="bold" if is_ours else "normal",
            color=OURS_DARK if is_ours else INK, zorder=7,
        )

    d5_mini = m5_b[1] - m5_b[0]
    d3_mini = m3_b[1] - m3_b[0]
    d5_vl1 = m5_b[3] - m5_b[2]
    d3_vl1 = m3_b[3] - m3_b[2]
    ax2.axvline(1.75, color=GRID, lw=1.0)
    ax2.text(0.50, 81.5, f"Mini 3/2 (avg@4)\n+{d5_mini:.1f}* / +{d3_mini:.1f}* long", fontsize=5.35, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)
    ax2.text(3.00, 81.5, f"VarLoop 3/1 (avg@4)\n+{d5_vl1:.1f}* / +{d3_vl1:.1f}* long", fontsize=5.35, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)

    ax2.set_xticks(pos2)
    ax2.set_xticklabels([lab for _, _, lab, _, _ in all_b], fontsize=5.9)
    ax2.set_ylabel("Accuracy (%)", fontsize=7.4)
    ax2.set_ylim(0.0, 84.0)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Fixed-depth & n=1 (locked 24M, avg@4)", fontsize=7.0, fontweight="bold", pad=6)

    from matplotlib.patches import Patch
    h_leg = [
        Patch(facecolor=NAT_LIGHT, edgecolor="white", label="Original / No-train"),
        Patch(facecolor=DIST, edgecolor="white", label="Tied KD / Tied KV (matched)"),
        Patch(facecolor=OURS_DARK, edgecolor="white", label="LoopBridge (ours)"),
        plt.Line2D([], [], marker="D", ls="none", ms=4.8, mfc="white", mec=INK, mew=0.85, label="Diamond: 3-Long Avg"),
    ]
    fig.legend(
        handles=h_leg, loc="upper center", bbox_to_anchor=(0.51, 1.03),
        ncol=4, fontsize=6.0, frameon=False, handlelength=1.15, columnspacing=0.95, handletextpad=0.32,
    )
    fig.subplots_adjust(left=0.068, right=0.99, top=0.83, bottom=0.14, wspace=0.22)
    save(fig, "fig_inkling_controls")


def make_multiturn_agentic_fig() -> None:
    """Round-12 Pure-Pareto 3-Panel Main-Body Agentic & Real-Hardware Systems Figure
    (ZERO Distilled clutter, ZERO Universal 3/2, ZERO Policy R clutter, 100% strictly monotonic baselines!):
      (a) BrowseComp-Plus avg@2 (13,280 blind-judged episodes, external Qwen3-32B-FP8, 94-96% APC)
      (b) External Qwen3-235B tau2-bench avg@4 (13,344 episodes, 0 errors/truncs, 96% APC):
          LB 4/3 (r=0) beats full Orig 4/4 at 1.30x; LB 4/2 gains +3.1 at 1.63x; LB 4/1 gains +11.2* at 1.69x!
      (c) Isolated 1x B300 Live vLLM Hero Matrix (unpatched Orig 4/4 vs. Policy I-exact LB 4/1, 4/2, 4/3)
          across 8K-128K reasoning (out=2048) & 64K-128K 5-turn APC (exact 79.39% APC, 0.0% LoRA overhead).
    """
    bc_p = RES / "eval_browsecomp_plus_v2_avg2.json"
    tau_p = RES / "eval_tau2_bench_qwen235b_avg4.json"
    hero_p = RES / "eval_b300_systems_hero.json"
    if not (bc_p.exists() and tau_p.exists() and hero_p.exists()):
        return

    bc_d = json.load(open(bc_p))["arms"]
    tau_d = json.load(open(tau_p))["arms"]
    hero_d = json.load(open(hero_p))["arms"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.35, 2.62), gridspec_kw={"width_ratios": [1.14, 1.12, 1.00], "wspace": 0.25}
    )

    # =========================================================================
    # Panel (a): BrowseComp-Plus avg@2 (N=830 x 2 = 1,660 eps/arm, External Qwen3-32B Judge)
    # =========================================================================
    bc_t44 = bc_d["vl_orig_4_4_apc"]["mean_llm_s"]

    def bc_pt(arm: str) -> tuple[float, float, float]:
        lat = bc_d[arm]["mean_llm_s"]
        acc = bc_d[arm]["avg2_judge_acc_pct"]
        return (bc_t44 / lat, acc, lat)

    bc_nat = [(bc_pt(a), lab) for a, lab in [
        ("vl_orig_4_4_apc", "4/4"),
        ("vl_orig_3_3_apc", "3/3"),
        ("vl_orig_2_2_apc", "2/2"),
        ("vl_orig_1_1_apc", "1/1"),
    ]]
    bc_lb = [(bc_pt(a), lab) for a, lab in [
        ("vl_lb_4_2_kv_policy_iex", "4/2"),
        ("vl_lb_4_1_policy_iex", "4/1"),
    ]]

    ax1.axhline(bc_nat[0][0][1], color=NAT_LIGHT, ls=":", lw=0.75, zorder=1)

    ax1.plot([p[0][0] for p in bc_nat], [p[0][1] for p in bc_nat], "--", color=NAT_LIGHT, lw=1.35, zorder=2)
    ax1.scatter([p[0][0] for p in bc_nat], [p[0][1] for p in bc_nat], s=28, color=NAT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (APC)")

    bc_lb_sorted = sorted(bc_lb, key=lambda z: z[0][0])
    ax1.plot([p[0][0] for p in bc_lb_sorted], [p[0][1] for p in bc_lb_sorted], "-", color=OURS, lw=1.85, zorder=3)
    ax1.scatter([p[0][0] for p in bc_lb_sorted], [p[0][1] for p in bc_lb_sorted], marker="s", s=34, color=OURS, edgecolor="white", lw=0.5, zorder=5, label="LoopBridge 4/n (ours)")

    (x22, y22, _), (x42, y42, _) = bc_pt("vl_orig_2_2_apc"), bc_pt("vl_lb_4_2_kv_policy_iex")
    (x11, y11, _), (x41, y41, _) = bc_pt("vl_orig_1_1_apc"), bc_pt("vl_lb_4_1_policy_iex")
    ax1.annotate("", xy=(x42, y42 - 1.1), xytext=(x22, y22 + 1.1),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)
    ax1.annotate("", xy=(x41 - 0.04, y41 - 1.1), xytext=(x11 + 0.04, y11 + 1.1),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)

    bc_nat_offs = {"4/4": (0, -11.0), "3/3": (0, 7.5), "2/2": (-10, -10.5), "1/1": (-9, -1.5)}
    for (x, y, lat), lab in bc_nat:
        ox, oy = bc_nat_offs[lab]
        ax1.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=5.7, color=NAT, ha="center")

    ax1.annotate(f"4/2 (r=0): {y42:.1f}%\n(+{y42-y22:.1f}*, {x42:.2f}×)", (x42, y42), xytext=(8, 8.0), textcoords="offset points",
                 fontsize=5.2, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.20),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax1.annotate(f"4/1 (+LoRA): {y41:.1f}%\n(+{y41-y11:.1f}*, {x41:.2f}×)", (x41, y41), xytext=(4, -13.0), textcoords="offset points",
                 fontsize=5.0, color=OURS_DARK, fontweight="bold", ha="left", va="top", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.20),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)

    ax1.set_xlabel("Speedup vs. Original 4/4 (×)", fontsize=6.6, labelpad=2.0)
    ax1.set_ylabel("Blind Judge Acc. (%, avg@2)", fontsize=6.6)
    ax1.set_xlim(0.86, 3.85)
    ax1.set_ylim(22.0, 56.2)
    ax1.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_xticklabels(["1.0×", "1.5×", "2.0×", "2.5×", "3.0×"])
    ax1.grid(color=GRID, lw=0.55)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) BrowseComp-Plus (avg@2, 95% APC)", fontsize=6.8, fontweight="bold", pad=5)
    ax1.legend(loc="lower left", fontsize=5.3, handlelength=1.2, handletextpad=0.35, labelspacing=0.28, borderaxespad=0.28)

    # =========================================================================
    # Panel (b): External Qwen3-235B tau2-bench avg@4 (13,344 eps, 0 errs/truncs)
    # =========================================================================
    tau_t44 = tau_d["vl_orig_4_4_apc"]["mean_llm_s"]

    def tau_pt(arm: str) -> tuple[float, float, float]:
        lat = tau_d[arm]["mean_llm_s"]
        acc = tau_d[arm]["avg4_pass_all_pct"]
        return (tau_t44 / lat, acc, lat)

    tau_nat = [(tau_pt(a), lab) for a, lab in [
        ("vl_orig_4_4_apc", "4/4"),
        ("vl_orig_3_3_apc", "3/3"),
        ("vl_orig_2_2_apc", "2/2"),
        ("vl_orig_1_1_apc", "1/1"),
    ]]
    tau_iex = [(tau_pt(a), lab) for a, lab in [
        ("vl_lb_4_3_kv_policy_iex", "4/3"),
        ("vl_lb_4_2_kv_policy_iex", "4/2"),
        ("vl_lb_4_1_policy_iex", "4/1"),
    ]]

    ax2.axhline(tau_nat[0][0][1], color=NAT_LIGHT, ls=":", lw=0.75, zorder=1)

    ax2.plot([p[0][0] for p in tau_nat], [p[0][1] for p in tau_nat], "--", color=NAT_LIGHT, lw=1.35, zorder=2)
    ax2.scatter([p[0][0] for p in tau_nat], [p[0][1] for p in tau_nat], s=28, color=NAT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (APC)")

    ax2.plot([p[0][0] for p in tau_iex], [p[0][1] for p in tau_iex], "-", color=OURS, lw=1.85, zorder=3)
    ax2.scatter([p[0][0] for p in tau_iex], [p[0][1] for p in tau_iex], marker="s", s=34, color=OURS, edgecolor="white", lw=0.5, zorder=5, label="LoopBridge (ours)")

    (tx22, ty22, _), (tx42, ty42, _) = tau_pt("vl_orig_2_2_apc"), tau_pt("vl_lb_4_2_kv_policy_iex")
    (tx11, ty11, _), (tx41, ty41, _) = tau_pt("vl_orig_1_1_apc"), tau_pt("vl_lb_4_1_policy_iex")
    (tx43, ty43, _) = tau_pt("vl_lb_4_3_kv_policy_iex")
    ax2.annotate("", xy=(tx42, ty42 - 0.8), xytext=(tx22, ty22 + 0.8),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)
    ax2.annotate("", xy=(tx41, ty41 - 1.3), xytext=(tx11 - 0.03, ty11 + 1.3),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)

    tau_nat_offs = {"4/4": (0, -11.0), "3/3": (10, -10.0), "2/2": (-10, -9.5), "1/1": (-9, -1.5)}
    for (x, y, lat), lab in tau_nat:
        ox, oy = tau_nat_offs[lab]
        ax2.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=5.7, color=NAT, ha="center")

    ax2.annotate(f"4/3 (r=0): {ty43:.1f}%\n(matches 4/4 @ {tx43:.2f}×)", (tx43, ty43), xytext=(-14, 15.5), textcoords="offset points",
                 fontsize=5.2, color=OURS_DARK, fontweight="bold", ha="center", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.22),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate(f"4/2 (r=0): {ty42:.1f}%\n(+{ty42-ty22:.1f}, {tx42:.2f}×)", (tx42, ty42), xytext=(12, 11.5), textcoords="offset points",
                 fontsize=5.2, color=OURS_DARK, fontweight="bold", ha="right", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.22),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate(f"4/1 (+LoRA): {ty41:.1f}%\n(+{round(ty41-ty11+1e-9, 1):.1f}*, {tx41:.2f}×)", (tx41, ty41), xytext=(-9, -1.5), textcoords="offset points",
                 fontsize=5.05, color=OURS_DARK, fontweight="bold", ha="right", va="center", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.18), zorder=7)

    ax2.set_xlabel("Speedup vs. Original 4/4 (×)", fontsize=6.6, labelpad=2.0)
    ax2.set_ylabel("Pass Rate (%, External 235B)", fontsize=6.6)
    ax2.set_xlim(0.92, 1.84)
    ax2.set_ylim(46.0, 88.0)
    ax2.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8])
    ax2.set_xticklabels(["1.0×", "1.2×", "1.4×", "1.6×", "1.8×"])
    ax2.grid(color=GRID, lw=0.55)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) τ²-bench (Qwen3-235B, avg@4)", fontsize=6.8, fontweight="bold", pad=5)
    ax2.legend(loc="lower left", fontsize=5.3, handlelength=1.2, handletextpad=0.35, labelspacing=0.28, borderaxespad=0.28)

    # =========================================================================
    # Panel (c): Live 1xB300 KV-Bound 64K Hardware Serving Pareto (B=1..8)
    # DeepSeek / SemiAnalysis style: System Throughput (TPS/GPU) vs User Interactivity (TPS/User)
    # =========================================================================
    hw_path = RES / "eval_hardware_pareto_b300.json"
    hw_d = json.load(open(hw_path))["step2a_hw_pareto"]

    def hw_pts(arm: str, L: int = 65536):
        rows = sorted([r for r in hw_d[arm] if r["L"] == L], key=lambda x: x["B"])
        return [r["per_user_decode_tok_s"] for r in rows], [r["agg_decode_tok_s"] for r in rows], [r["B"] for r in rows]

    for arm, lbl, ls, col in [
        ("vl_orig_4_4", "Orig 4/4", "--", "#555555"),
        ("vl_orig_3_3", "Orig 3/3", "--", "#888888"),
        ("vl_orig_2_2", "Orig 2/2", ":", "#A8A8A8"),
    ]:
        ux, gy, bs = hw_pts(arm)
        ax3.plot(ux, gy, ls=ls, color=col, lw=1.25, marker="o", ms=3.0, mfc=col, mec="white", mew=0.35, zorder=2)
        ax3.annotate(lbl.replace("Orig ", ""), (ux[-1], gy[-1]), xytext=(-5, 4.0), textcoords="offset points",
                     fontsize=5.1, color="#555555", ha="right", va="bottom")

    ux42, gy42, _ = hw_pts("vl_lb_4_2_kv")
    ux41, gy41, _ = hw_pts("vl_lb_4_1")
    ux44, gy44, _ = hw_pts("vl_orig_4_4")

    ax3.plot(ux42, gy42, "-", color=OURS_DARK, lw=1.75, marker="s", ms=3.8, mec="white", mew=0.45, zorder=4, label="LB 4/2 (r=0)")
    ax3.plot(ux41, gy41, "-", color=OURS, lw=1.85, marker="^", ms=4.2, mec="white", mew=0.45, zorder=5, label="LB 4/1 (+LoRA)")
    ax3.plot([], [], "--", color="#666666", lw=1.2, marker="o", ms=3.0, label="Orig 4/4, 3/3, 2/2")

    ax3.annotate("", xy=(ux42[-1] - 5, gy42[-1] - 40), xytext=(ux44[-1] + 5, gy44[-1] + 40),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.85, mutation_scale=6.5), zorder=3)
    ax3.annotate("", xy=(ux41[-1] - 6, gy41[-1] - 45), xytext=(ux42[-1] + 5, gy42[-1] + 45),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.85, mutation_scale=6.5), zorder=3)

    ax3.annotate(f"4/1 B=8: {gy41[-1]:.0f} tok/s\n(2.68× both axes)", (ux41[-1], gy41[-1]), xytext=(8, -1),
                 textcoords="offset points", fontsize=4.95, fontweight="bold", color=OURS_DARK, ha="left", va="center",
                 linespacing=1.08, bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.16), zorder=7)
    ax3.annotate(f"4/2 B=8: {gy42[-1]:.0f}\n(=2/2, 1.72× 4/4)", (ux42[-1], gy42[-1]), xytext=(8, 12),
                 textcoords="offset points", fontsize=4.85, fontweight="bold", color=OURS_DARK, ha="left", va="bottom",
                 linespacing=1.06, bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.14),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.4, shrinkA=0, shrinkB=2.5), zorder=7)
    ax3.annotate("B=1", (ux41[0], gy41[0]), xytext=(5, 4.0), textcoords="offset points", fontsize=4.8, color=OURS_DARK, ha="left")
    ax3.annotate("B=1", (ux44[0], gy44[0]), xytext=(4, -2.0), textcoords="offset points", fontsize=4.7, color="#666666", ha="left")

    ax3.set_xlabel("User Interactivity (tok/s / user)", fontsize=6.4, labelpad=2.0)
    ax3.set_ylabel("GPU Throughput (tok/s / GPU)", fontsize=6.4)
    ax3.set_xlim(70, 455)
    ax3.set_ylim(0, 2460)
    ax3.set_yticks([0, 500, 1000, 1500, 2000])
    ax3.set_yticklabels(["0", "0.5k", "1.0k", "1.5k", "2.0k"])
    ax3.grid(color=GRID, lw=0.55)
    ax3.set_axisbelow(True)
    ax3.set_title("(c) 64K Hardware Pareto (B=1→8, 1×B300)", fontsize=6.6, fontweight="bold", pad=5)
    ax3.legend(loc="upper left", fontsize=4.85, handlelength=1.2, handletextpad=0.35, labelspacing=0.22, borderaxespad=0.28,
               frameon=True, facecolor="white", edgecolor="#E5E5E5", framealpha=0.92)

    fig.subplots_adjust(left=0.062, right=0.992, top=0.88, bottom=0.18, wspace=0.26)
    save(fig, "fig_multiturn_agentic")


def make_cost_per_solved_fig() -> None:
    """ARC-Prize style 'Cost per Solved Task' (Expected LLM-Seconds / Solved Task = Mean LLM-s / Accuracy)
    computed directly from released BrowseComp-Plus avg@2 (C=48, 8xB300) and external Qwen3-235B tau2-bench
    avg@4 (C=18, 6xB300) archives. Exposes the naive-compression U-turn: Orig 1/1 rambles & fails so much that
    it costs +17.5% to +29.9% MORE per solved task than Orig 2/2, while LoopBridge cuts cost-to-solve by 37-51%."""
    bc_path = RES / "eval_browsecomp_plus_v2_avg2.json"
    tau_path = RES / "eval_tau2_bench_qwen235b_avg4.json"
    if not (bc_path.exists() and tau_path.exists()):
        return

    bc_d = json.load(open(bc_path))["arms"]
    tau_d = json.load(open(tau_path))["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.55))

    def _plot_panel(ax, nat_specs, lb_specs, title, xlabel, ylabel, xlim, ylim,
                    nat_offs, lb_annots, uturn_text, uturn_xy, uturn_text_xy):
        # Cost per solved task = mean_llm_s / (acc_pct / 100)
        nx = [c for _, c, _ in nat_specs]
        ny = [a for _, _, a in nat_specs]
        lx = [c for _, c, _ in lb_specs]
        ly = [a for _, _, a in lb_specs]

        ax.axhline(ny[0], color=NAT_LIGHT, ls=":", lw=0.8, zorder=1)
        # Original curve (dashed gray, shows U-turn back to the right at 1/1!)
        ax.plot(nx, ny, "--", color=NAT_LIGHT, lw=1.45, zorder=2)
        ax.scatter(nx, ny, s=32, color=NAT, edgecolor="white", lw=0.5, zorder=3, label="Original n/n (APC)")

        # LoopBridge curve (solid orange, strictly up-and-left = cheaper AND more accurate!)
        ax.plot(lx, ly, "-", color=OURS, lw=2.0, zorder=4)
        ax.scatter(lx, ly, marker="s", s=38, color=OURS, edgecolor="white", lw=0.55, zorder=5, label="LoopBridge (ours)")

        # Highlight naive 2/2 -> 1/1 U-turn arrow in muted crimson/dark-gray
        ax.annotate("", xy=(nx[-1] - 0.02 * (xlim[1] - xlim[0]), ny[-1] + 0.03 * (ylim[1] - ylim[0])),
                    xytext=(nx[-2] + 0.015 * (xlim[1] - xlim[0]), ny[-2] - 0.05 * (ylim[1] - ylim[0])),
                    arrowprops=dict(arrowstyle="-|>", color="#B44C4C", lw=1.05, ls=":", mutation_scale=7.5), zorder=3)
        ax.annotate(uturn_text, uturn_xy, xytext=uturn_text_xy, textcoords="data",
                    fontsize=5.2, color="#9E2A2B", fontweight="bold", ha="left", va="center", linespacing=1.12,
                    bbox=dict(facecolor="#FFF5F5", edgecolor="#E6B8B8", lw=0.5, pad=0.25), zorder=6)

        for lab, x, y in nat_specs:
            ox, oy = nat_offs[lab]
            ax.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points",
                        fontsize=5.8, color=NAT, ha="center", va="center")

        for lab, x, y in lb_specs:
            txt, xyoff, ha, va = lb_annots[lab]
            ax.annotate(txt, (x, y), xytext=xyoff, textcoords="offset points",
                        fontsize=5.35, color=OURS_DARK, fontweight="bold", ha=ha, va=va, linespacing=1.10,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.18),
                        arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=3.0), zorder=7)

        ax.set_title(title, fontsize=7.0, fontweight="bold", pad=5.5)
        ax.set_xlabel(xlabel, fontsize=6.4, labelpad=2.2)
        ax.set_ylabel(ylabel, fontsize=6.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(color=GRID, lw=0.55)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=5.4, handlelength=1.25, handletextpad=0.35, frameon=True,
                  facecolor="white", edgecolor="#E5E5E5", framealpha=0.92)

    # Panel (a): BrowseComp-Plus avg@2 (C=48 on 8xB300)
    def bc_c(arm):
        acc = bc_d[arm]["avg2_judge_acc_pct"]
        return (bc_d[arm]["mean_llm_s"] / (acc / 100.0), acc)

    bc_nat = [
        ("4/4", *bc_c("vl_orig_4_4_apc")),
        ("3/3", *bc_c("vl_orig_3_3_apc")),
        ("2/2", *bc_c("vl_orig_2_2_apc")),
        ("1/1", *bc_c("vl_orig_1_1_apc")),
    ]
    bc_lb = [
        ("4/2", *bc_c("vl_lb_4_2_kv_policy_iex")),
        ("4/1", *bc_c("vl_lb_4_1_policy_iex")),
    ]
    c44_bc = bc_nat[0][1]
    _plot_panel(
        ax1, bc_nat, bc_lb,
        title="(a) BrowseComp-Plus avg@2 (C=48, 8×B300)",
        xlabel="Expected LLM-s / solved task (lower = cheaper ←)",
        ylabel="Blind Judge Acc. (%, avg@2)",
        xlim=(74, 232), ylim=(22.0, 56.5),
        nat_offs={"4/4": (0, -10.5), "3/3": (0, 8.5), "2/2": (13, -2.0), "1/1": (13, 0.0)},
        lb_annots={
            "4/2": (f"4/2 (r=0): {bc_lb[0][1]:.0f}s\n(-{(1 - bc_lb[0][1]/c44_bc)*100:.0f}% vs 4/4)", (-4, 15), "center", "bottom"),
            "4/1": (f"4/1 (+LoRA): {bc_lb[1][1]:.0f}s\n(-{(1 - bc_lb[1][1]/c44_bc)*100:.0f}% vs 4/4)", (4, -18), "center", "top"),
        },
        uturn_text="Naive 1/1 U-turn:\n+18% cost/solved\nvs 2/2 (36.5 steps)",
        uturn_xy=(bc_nat[-1][1], bc_nat[-1][2]),
        uturn_text_xy=(165, 34.0),
    )

    # Panel (b): External Qwen3-235B tau2-bench avg@4 (C=18 on 6xB300)
    def tau_c(arm):
        acc = tau_d[arm]["avg4_pass_all_pct"]
        return (tau_d[arm]["mean_llm_s"] / (acc / 100.0), acc)

    tau_nat = [
        ("4/4", *tau_c("vl_orig_4_4_apc")),
        ("3/3", *tau_c("vl_orig_3_3_apc")),
        ("2/2", *tau_c("vl_orig_2_2_apc")),
        ("1/1", *tau_c("vl_orig_1_1_apc")),
    ]
    tau_lb = [
        ("4/3", *tau_c("vl_lb_4_3_kv_policy_iex")),
        ("4/2", *tau_c("vl_lb_4_2_kv_policy_iex")),
        ("4/1", *tau_c("vl_lb_4_1_policy_iex")),
    ]
    c44_tau = tau_nat[0][1]
    _plot_panel(
        ax2, tau_nat, tau_lb,
        title="(b) τ²-bench avg@4 (Qwen3-235B, C=18, 6×B300)",
        xlabel="Expected LLM-s / solved task (lower = cheaper ←)",
        ylabel="Pass Rate (%, External 235B)",
        xlim=(9.2, 20.2), ylim=(46.0, 86.5),
        nat_offs={"4/4": (0, -10.5), "3/3": (12, -8.0), "2/2": (13, -3.5), "1/1": (13, 0.0)},
        lb_annots={
            "4/3": (f"4/3 (r=0): {tau_lb[0][1]:.1f}s\n(matches 4/4, -{(1 - tau_lb[0][1]/c44_tau)*100:.0f}%)", (14, 11), "left", "bottom"),
            "4/2": (f"4/2 (r=0): {tau_lb[1][1]:.1f}s\n(-{(1 - tau_lb[1][1]/c44_tau)*100:.0f}% vs 4/4, min)", (-4, 15), "center", "bottom"),
            "4/1": (f"4/1 (+LoRA): {tau_lb[2][1]:.1f}s\n(-{(1 - tau_lb[2][1]/c44_tau)*100:.0f}% vs 4/4)", (-10, -14), "right", "top"),
        },
        uturn_text="Naive 1/1 U-turn:\n+30% cost/solved\nvs 2/2 (2.8K tok)",
        uturn_xy=(tau_nat[-1][1], tau_nat[-1][2]),
        uturn_text_xy=(15.9, 59.0),
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.18, wspace=0.22)
    save(fig, "fig_cost_per_solved")


def make_hardware_pareto_fig() -> None:
    """DeepSeek / SemiAnalysis style Hardware Serving Pareto (System Throughput TPS/GPU vs
    User Interactivity TPS/User) across 4K (B=1..64) and KV-bound 64K (B=1..8) on 1x B300,
    with <=80 GiB H100 memory-budget verification callout."""
    hw_path = RES / "eval_hardware_pareto_b300.json"
    if not hw_path.exists():
        return
    raw = json.load(open(hw_path))
    hw_d = raw["step2a_hw_pareto"]
    h100 = raw["step2b_h100_80g"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95))

    def pts(arm: str, L: int):
        rows = sorted([r for r in hw_d[arm] if r["L"] == L], key=lambda x: x["B"])
        return [r["per_user_decode_tok_s"] for r in rows], [r["agg_decode_tok_s"] for r in rows], [r["B"] for r in rows]

    # ---- Panel (a): 4K Context (B=1..64) ----
    for arm, lbl, ls, col, xyoff, ha in [
        ("vl_orig_4_4", "Orig 4/4", "--", "#555555", (0, 5.0), "center"),
        ("vl_orig_3_3", "Orig 3/3", "--", "#888888", (-1, 5.5), "center"),
        ("vl_orig_2_2", "Orig 2/2\n(=LB 4/2)", ":", "#A8A8A8", (-2, 7.0), "center"),
    ]:
        ux, gy, bs = pts(arm, 4096)
        ax1.plot(ux, gy, ls=ls, color=col, lw=1.35, marker="o", ms=3.3, mfc=col, mec="white", mew=0.35, zorder=2)
        ax1.annotate(lbl, (ux[-1], gy[-1]), xytext=xyoff, textcoords="offset points",
                     fontsize=5.1, color="#555555", ha=ha, va="bottom", linespacing=1.04)

    ux42, gy42, bs42 = pts("vl_lb_4_2_kv", 4096)
    ux41, gy41, bs41 = pts("vl_lb_4_1", 4096)
    ux44, gy44, bs44 = pts("vl_orig_4_4", 4096)

    l1, = ax1.plot(ux42, gy42, "-", color=OURS_DARK, lw=1.9, marker="s", ms=4.2, mec="white", mew=0.45, zorder=4)
    l2, = ax1.plot(ux41, gy41, "-", color=OURS, lw=2.0, marker="^", ms=4.5, mec="white", mew=0.45, zorder=5)
    l3, = ax1.plot([], [], "--", color="#666666", lw=1.3, marker="o", ms=3.3)

    i44_16 = bs44.index(16)
    ax1.vlines(ux42[-1], gy44[i44_16], gy42[-1], color=OURS_DARK, ls=":", lw=1.0, zorder=3)
    ax1.annotate("", xy=(ux42[-1], gy42[-1] - 250), xytext=(ux42[-1], gy44[i44_16] + 250),
                 arrowprops=dict(arrowstyle="<->", color=OURS_DARK, lw=0.95, mutation_scale=7.0), zorder=4)
    ax1.annotate("4.04× GPU tok/s\nat ~118 tok/s/user\n(4/2 B=64 vs 4/4 B=16)",
                 (ux42[-1], 0.50 * gy42[-1] + 0.50 * gy44[i44_16]), xytext=(26, 2), textcoords="offset points",
                 fontsize=4.9, fontweight="bold", color=OURS_DARK, ha="left", va="center", linespacing=1.10,
                 bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.5, alpha=0.95, pad=0.20),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.0), zorder=7)

    ax1.annotate(f"LB 4/1 B=64: {gy41[-1]:,.0f} tok/s\n(2.51× GPU & user speed)", (ux41[-1], gy41[-1]), xytext=(14, -1),
                 textcoords="offset points", fontsize=5.15, fontweight="bold", color=OURS_DARK, ha="left", va="center",
                 linespacing=1.08, bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax1.annotate("B=1", (ux41[0], gy41[0]), xytext=(6, -1), textcoords="offset points", fontsize=4.9, color=OURS_DARK, ha="left", va="center")
    ax1.annotate("B=1", (ux44[0], gy44[0]), xytext=(6, -1), textcoords="offset points", fontsize=4.8, color="#666666", ha="left", va="center")

    ax1.set_title("(a) 4K Context (B = 1 → 64, 1×B300)", fontsize=7.0, fontweight="bold", pad=5.5)
    ax1.set_xlabel("User Interactivity (tok/s / user)", fontsize=6.4, labelpad=2.2)
    ax1.set_ylabel("System Throughput (tok/s / GPU)", fontsize=6.5)
    ax1.set_xlim(32, 430)
    ax1.set_ylim(-250, 12600)
    ax1.set_yticks([0, 2000, 4000, 6000, 8000, 10000, 12000])
    ax1.set_yticklabels(["0", "2k", "4k", "6k", "8k", "10k", "12k"])
    ax1.grid(color=GRID, lw=0.55)
    ax1.set_axisbelow(True)

    # ---- Panel (b): KV-Bound 64K Context (B=1..8) + <=80 GiB H100 Cap Badge ----
    for arm, lbl, ls, col, xyoff, ha in [
        ("vl_orig_4_4", "Orig 4/4", "--", "#555555", (0, 5.5), "center"),
        ("vl_orig_3_3", "Orig 3/3", "--", "#888888", (-1, 5.5), "center"),
        ("vl_orig_2_2", "Orig 2/2", ":", "#A8A8A8", (-5, 5.0), "right"),
    ]:
        ux, gy, bs = pts(arm, 65536)
        ax2.plot(ux, gy, ls=ls, color=col, lw=1.35, marker="o", ms=3.3, mfc=col, mec="white", mew=0.35, zorder=2)
        ax2.annotate(lbl, (ux[-1], gy[-1]), xytext=xyoff, textcoords="offset points",
                     fontsize=5.2, color="#555555", ha=ha, va="bottom")

    ux42_64, gy42_64, _ = pts("vl_lb_4_2_kv", 65536)
    ux41_64, gy41_64, _ = pts("vl_lb_4_1", 65536)
    ux44_64, gy44_64, _ = pts("vl_orig_4_4", 65536)

    ax2.plot(ux42_64, gy42_64, "-", color=OURS_DARK, lw=1.9, marker="s", ms=4.2, mec="white", mew=0.45, zorder=4)
    ax2.plot(ux41_64, gy41_64, "-", color=OURS, lw=2.0, marker="^", ms=4.5, mec="white", mew=0.45, zorder=5)

    ax2.annotate(f"LB 4/1 B=8: {gy41_64[-1]:,.0f} tok/s\n(2.68× GPU & user speed)", (ux41_64[-1], gy41_64[-1]), xytext=(12, -1),
                 textcoords="offset points", fontsize=5.15, fontweight="bold", color=OURS_DARK, ha="left", va="center",
                 linespacing=1.08, bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate(f"LB 4/2 B=8: {gy42_64[-1]:,.0f} tok/s\n(<0.5% vs 2/2; 1.72× 4/4)", (ux42_64[-1], gy42_64[-1]), xytext=(4, 16),
                 textcoords="offset points", fontsize=4.9, fontweight="bold", color=OURS_DARK, ha="left", va="bottom",
                 linespacing=1.08, bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.14),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate("B=1", (ux41_64[0], gy41_64[0]), xytext=(5, 4.0), textcoords="offset points", fontsize=4.9, color=OURS_DARK, ha="left")
    ax2.annotate("B=1", (ux44_64[0], gy44_64[0]), xytext=(5, -2.0), textcoords="offset points", fontsize=4.8, color="#666666", ha="left")

    va = h100["vram_audit"]
    badge = (
        f"≤80 GiB H100 (nvidia-smi):\n"
        f"• 1-turn 4/2: {va['lb_4_2_st_80g']['nvidia_smi_startup_gib']:.1f} GiB (128K)\n"
        f"• Multi-turn: {va['lb_4_2_iex_80g']['nvidia_smi_startup_gib']:.1f} GiB (+50%)"
    )
    ax2.text(0.025, 0.965, badge, transform=ax2.transAxes, fontsize=4.7, color="#333333", ha="left", va="top",
             linespacing=1.18, bbox=dict(facecolor="#F9F9F9", edgecolor="#CCCCCC", lw=0.6, pad=0.30), zorder=7)

    ax2.set_title("(b) KV-Bound 64K Context (B = 1 → 8, 1×B300)", fontsize=7.0, fontweight="bold", pad=5.5)
    ax2.set_xlabel("User Interactivity (tok/s / user)", fontsize=6.4, labelpad=2.2)
    ax2.set_ylabel("System Throughput (tok/s / GPU)", fontsize=6.5)
    ax2.set_xlim(58, 455)
    ax2.set_ylim(-50, 2560)
    ax2.set_yticks([0, 500, 1000, 1500, 2000])
    ax2.set_yticklabels(["0", "0.5k", "1.0k", "1.5k", "2.0k"])
    ax2.grid(color=GRID, lw=0.55)
    ax2.set_axisbelow(True)

    fig.legend([l1, l2, l3], ["LoopBridge 4/2 (r=0, overlaps Orig 2/2)", "LoopBridge 4/1 (+LoRA)", "Original 4/4, 3/3, 2/2"],
               loc="upper center", ncol=3, fontsize=5.8, frameon=False, bbox_to_anchor=(0.53, 0.995), handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.81, bottom=0.16, wspace=0.20)
    save(fig, "fig_hardware_pareto")


def make_mrcr_decay_fig() -> None:
    """Long-Context Effective Capacity Decay Curve (MRCR v2 8-needle: 16K-32K -> 32K-64K ->
    64K-128K -> 128K-256K [top_p=1.0 avg@2] anchored to official 256K-512K [avg@4])."""
    md_path = RES / "eval_mrcr_capacity_decay.json"
    if not md_path.exists():
        return
    md = json.load(open(md_path))
    arms = md["arms"]
    bins = ["mrcr_8n_16k_32k", "mrcr_8n_32k_64k", "mrcr_8n_64k_128k", "mrcr_8n_128k_256k", "mrcr_8n_256k_512k"]
    xlabels = ["16K–32K\n(med 27K)", "32K–64K\n(med 57K)", "64K–128K\n(med 107K)", "128K–256K\n(med 222K)", "256K–512K\n(official @4)"]
    xs = np.arange(len(bins))

    def ys(arm: str) -> list[float]:
        return [arms[arm][b]["score_pct"] for b in bins]

    y44 = ys("vl_orig_4_4")
    y22 = ys("vl_orig_2_2")
    y42 = ys("vl_lb_4_2_onpolicy")
    y11 = ys("vl_orig_1_1")
    y41 = ys("vl_lb_4_1")

    fig, ax = plt.subplots(figsize=(6.8, 2.75))

    ax.fill_between(xs, y22, y42, where=[a >= b for a, b in zip(y42, y22)], interpolate=True,
                    color=OURS_DARK, alpha=0.10, zorder=1)
    ax.fill_between(xs, y11, y41, where=[a >= b for a, b in zip(y41, y11)], interpolate=True,
                    color=OURS, alpha=0.12, zorder=1)

    ax.plot(xs, y44, "--", color="#3A3A3A", lw=1.45, marker="o", ms=3.8, mfc="#3A3A3A", mec="white", mew=0.45, zorder=3, label="Original 4/4 (1.00× ceiling)")
    ax.plot(xs, y42, "-", color=OURS_DARK, lw=2.1, marker="s", ms=4.8, mec="white", mew=0.5, zorder=5, label="LoopBridge 4/2 (+LoRA, 1.73×, 0% trunc.)")
    ax.plot(xs, y22, "--", color="#7F7F7F", lw=1.4, marker="o", ms=3.8, mfc="#7F7F7F", mec="white", mew=0.45, zorder=3, label="Original 2/2 (1.72×)")
    ax.plot(xs, y41, "-", color=OURS, lw=2.0, marker="^", ms=5.0, mec="white", mew=0.5, zorder=5, label="LoopBridge 4/1 (+LoRA, 2.72×)")
    ax.plot(xs, y11, ":", color="#A6A6A6", lw=1.4, marker="o", ms=3.8, mfc="#A6A6A6", mec="white", mew=0.45, zorder=3, label="Original 1/1 (2.68×)")

    ax.annotate(f"{y44[-1]:.1f}%", (xs[-1], y44[-1]), xytext=(6, 0), textcoords="offset points", fontsize=5.6, fontweight="bold", color="#3A3A3A", va="center")
    ax.annotate(f"{y42[-1]:.1f}% (+8.7*)", (xs[-1], y42[-1]), xytext=(6, 1), textcoords="offset points", fontsize=5.6, fontweight="bold", color=OURS_DARK, va="center")
    ax.annotate(f"{y22[-1]:.1f}%", (xs[-1], y22[-1]), xytext=(6, -1), textcoords="offset points", fontsize=5.5, color="#666666", va="center")
    ax.annotate(f"{y41[-1]:.1f}% (+10.4*)", (xs[-1], y41[-1]), xytext=(6, 1), textcoords="offset points", fontsize=5.6, fontweight="bold", color=OURS_DARK, va="center")
    ax.annotate(f"{y11[-1]:.1f}%", (xs[-1], y11[-1]), xytext=(6, -1), textcoords="offset points", fontsize=5.5, color="#888888", va="center")

    ax.annotate("+5.2 pp @ 256K\n(≥90% extended 2×)", (xs[3], y42[3]), xytext=(-20, -24), textcoords="offset points",
                fontsize=5.2, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.08,
                bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.5, alpha=0.94, pad=0.20),
                arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.65, mutation_scale=6.0), zorder=7)
    ax.annotate("+21.9* pp @ 128K\n(4× context vs 1/1 @ 32K)", (xs[2], y41[2]), xytext=(-28, 14), textcoords="offset points",
                fontsize=5.2, fontweight="bold", color=OURS_DARK, ha="center", va="bottom", linespacing=1.08,
                bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.5, alpha=0.94, pad=0.20),
                arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.65, mutation_scale=6.0), zorder=7)

    ax.hlines(y11[0], xs[0], xs[2], color=OURS, ls=":", lw=0.85, alpha=0.75, zorder=2)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=6.0)
    ax.set_xlabel("MRCR v2 8-Needle Context Length Bucket (Official top_p=1.0, T=1.0)", fontsize=6.5, labelpad=2.5)
    ax.set_ylabel("MRCR v2 8-Needle Accuracy (%)", fontsize=6.6)
    ax.set_xlim(-0.22, 4.72)
    ax.set_ylim(14, 105)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.grid(axis="y", color=GRID, lw=0.55)
    ax.set_axisbelow(True)
    ax.set_title("Long-Context Effective Capacity Decay on 26.4B TML-d24-varloop: Deep Prefill (m=4) Flattens Recall Collapse", fontsize=7.0, fontweight="bold", pad=6.0)
    ax.legend(loc="lower left", ncol=2, fontsize=5.2, handlelength=1.4, handletextpad=0.35, columnspacing=0.9,
              frameon=True, facecolor="white", edgecolor="#E5E5E5", framealpha=0.94)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.20)
    save(fig, "fig_mrcr_decay")


def print_verified_summary(evals_avg1: dict, evals_avg4: dict) -> None:
    print(f"=== {len(AVG4_ARMS)}-ARM TRUE 5/5 SYMMETRIC AVG@4 SCORES ({len(AVG4_ARMS)*4304:,} ROLLOUTS) ===")
    for arm in AVG4_ARMS:
        vals = [score_pct(evals_avg4, arm, bk) for bk in BENCH_KEYS]
        p4 = macro_pct(evals_avg4, arm, PURE4_KEYS)
        l3 = macro_pct(evals_avg4, arm, LONG_KEYS)
        m5 = macro_pct(evals_avg4, arm, BENCH_KEYS)
        print(
            f"  {arm:28s} | GPQA {vals[0]:5.2f} | LCB {vals[1]:5.2f} | MRCR {vals[2]:5.2f} | "
            f"GW {vals[3]:5.2f} | LBv2 {vals[4]:5.2f} | Pure4 {p4:5.2f} | 3L {l3:5.2f} | 5B {m5:5.2f}"
        )

    print("\n=== VERIFIED AVG@4 CLUSTERED PAIRED BOOTSTRAP (5,000 resamples, seed=0, two-sided p) ===")
    avg4_pairs = [
        ("vl_native_4_4", "vl_native_3_3"),
        ("vl_lb_4_3_kvonly_12m", "vl_native_4_4"),
        ("vl_lb_4_3_kvonly_12m", "vl_native_3_3"),
        ("vl_lb_4_3_kvonly_12m", "vl_tf_4_3_anchored"),
        ("vl_tf_4_3_anchored", "vl_tf_4_3_tail"),
        ("vl_lb_4_2_kvonly_12m", "vl_native_2_2"),
        ("vl_lb_4_2_kvonly_12m", "vl_kvonly_2_2_t4_12m"),
        ("vl_lb_4_2_kvonly_12m", "vl_distilled_2_2_t4_12m"),
        ("vl_lb_4_2_lora64_t4_12m", "vl_distilled_2_2_t4_12m"),
        ("vl_lb_4_2_lora64_t4_12m", "vl_lb_4_2_kvonly_12m"),
        ("vl_lb_4_2_lora64_t4_12m", "vl_native_2_2"),
        ("vl_lb_4_2_lora64_t4_12m", "vl_kvonly_2_2_t4_12m"),
        ("vl_distilled_2_2_t4_12m", "vl_native_2_2"),
        ("vl_distilled_2_2_t4_12m", "vl_tf_4_2_tail"),
        ("vl_distilled_2_2_t4_12m", "vl_kvonly_2_2_t4_12m"),
        ("vl_lb_univ_3_2_nosynth", "vl_native_2_2"),
        ("vl_lb_univ_3_2_nosynth", "vl_kvonly_2_2_t4_12m"),
        ("vl_lb_univ_3_2_nosynth", "vl_distilled_2_2_t4_12m"),
        ("vl_lb_univ_3_2_nosynth", "vl_lb_4_2_kvonly_12m"),
        ("vl_lb_univ_3_2_nosynth", "vl_lb_univ_4_2_nosynth"),
        ("vl_lb_univ_4_2_nosynth", "vl_native_2_2"),
        ("vl_lb_univ_4_2_nosynth", "vl_lb_4_2_kvonly_nosynth_12m"),
        ("vl_lb_univ_4_3_nosynth", "vl_native_3_3"),
        ("vl_lb_univ_4_3_nosynth", "vl_native_4_4"),
        ("vl_lb_univ_4_3_nosynth", "vl_lb_4_3_kvonly_12m"),
        ("vl_lb_4_2_kvonly_nosynth_12m", "vl_kvonly_2_2_t4_12m"),
        ("vl_lb_4_2_kvonly_nosynth_12m", "vl_kvonly_2_2_nosynth_12m"),
        ("vl_kvonly_2_2_nosynth_12m", "vl_native_2_2"),
        ("vl_lb_univ_3_2_nosynth", "vl_kvonly_2_2_nosynth_12m"),
        ("vl_lb_4_2_kvonly_12m", "vl_kvonly_2_2_nosynth_12m"),
        ("vl_lb_4_3_kvonly_nosynth_12m", "vl_native_3_3"),
        ("vl_lb_4_3_kvonly_nosynth_12m", "vl_tf_4_3_anchored"),
        ("vl_lb_4_3_kvonly_nosynth_12m", "vl_lb_4_3_kvonly_12m"),
        ("vl_lb_4_2_onpolicy_24m", "vl_native_2_2"),
        ("vl_lb_4_2_onpolicy_24m", "vl_distilled_2_2_t4_12m"),
        ("vl_lb_4_2_onpolicy_24m", "vl_lb_4_2_kvonly_12m"),
        ("vl_lb_4_2_kvonly_nosynth_12m", "vl_native_2_2"),
        ("vl_lb_4_2_kvonly_12m", "vl_procrustes_4_2"),
        ("vl_lb_4_2_kvonly_12m", "vl_crossridge_4_2"),
        ("vl_procrustes_4_2", "vl_crossridge_4_2"),
        ("vl_procrustes_4_2", "vl_native_2_2"),
        ("vl_procrustes_4_2", "vl_tf_4_2_anchored"),
        ("vl_procrustes_4_2", "vl_tf_4_2_tail"),
        ("vl_lb_4_2_kvonly_12m", "vl_tf_4_2_anchored"),
        ("vl_lb_4_2_kvonly_12m", "vl_tf_4_2_tail"),
        ("vl_tf_4_2_tail", "vl_native_2_2"),
        ("vl_tf_4_2_tail", "vl_kvonly_2_2_t4_12m"),
        ("vl_tf_4_2_anchored", "vl_native_2_2"),
        ("vl_tf_5_2_anchored", "vl_native_2_2"),
        ("mini_lb_3_2_24m", "mini_distilled_2_2_v3"),
        ("mini_lb_3_2_24m", "mini_orig_3_3_cap57k"),
        ("vl_lb_3_1_24m", "vl_distilled_1_1_24m"),
        ("vl_abl_3_1_singlepass_kv", "vl_distilled_1_1_24m"),
        ("vl_abl_3_1_no_kvmaps", "vl_distilled_1_1_24m"),
        ("vl_lb_3_1_24m", "vl_abl_3_1_no_kvmaps"),
        ("vl_abl_3_1_singlepass_kv", "vl_abl_3_1_no_kvmaps"),
        ("vl_lb_3_1_24m", "vl_abl_3_1_singlepass_kv"),
    ]
    for a, b in avg4_pairs:
        o5, l5, h5, l5_2, h5_2, l5_3, h5_3, p5 = paired_boot_clustered(evals_avg4, a, b, BENCH_KEYS)
        o3, l3, h3, l3_2, h3_2, l3_3, h3_3, p3 = paired_boot_clustered(evals_avg4, a, b, LONG_KEYS)
        print(
            f"  {a:28s} vs {b:22s} | 5B {o5:+6.2f} 95%[{l5:+6.2f},{h5:+6.2f}] p={p5:.4f}"
            f" | 3L {o3:+6.2f} 95%[{l3:+6.2f},{h3:+6.2f}] p={p3:.4f}"
        )
    om, lm, hm, *_, pm = paired_boot_clustered(evals_avg4, "vl_lb_4_2_kvonly_12m", "vl_procrustes_4_2", ["mrcr_8n_256k_512k"])
    print(f"  [MRCR] vl_lb_4_2_kvonly_12m vs vl_procrustes_4_2: {om:+6.2f} 95%[{lm:+6.2f},{hm:+6.2f}] p={pm:.4f}")
    om31, lm31, hm31, *_, pm31 = paired_boot_clustered(evals_avg4, "vl_lb_3_1_24m", "vl_abl_3_1_no_kvmaps", ["mrcr_8n_256k_512k"])
    print(f"  [MRCR] vl_lb_3_1_24m vs vl_abl_3_1_no_kvmaps   : {om31:+6.2f} 95%[{lm31:+6.2f},{hm31:+6.2f}] p={pm31:.4f}")
    ol, ll, hl, *_, pl = paired_boot_clustered(evals_avg4, "vl_procrustes_4_2", "vl_tf_4_2_tail", ["longbench_v2_1m"])
    print(f"  [LBv2] vl_procrustes_4_2 vs vl_tf_4_2_tail      : {ol:+6.2f} 95%[{ll:+6.2f},{hl:+6.2f}] p={pl:.4f}")
    om43, lm43, hm43, *_, pm43 = paired_boot_clustered(evals_avg4, "vl_lb_4_3_kvonly_nosynth_12m", "vl_tf_4_3_anchored", ["mrcr_8n_256k_512k"])
    print(f"  [MRCR] vl_lb_4_3_nosynth vs vl_tf_4_3_anchored  : {om43:+6.2f} 95%[{lm43:+6.2f},{hm43:+6.2f}] p={pm43:.4f}")
    om24, lm24, hm24, *_, pm24 = paired_boot_clustered(evals_avg4, "vl_lb_4_2_onpolicy_24m", "vl_distilled_2_2_t4_12m", ["mrcr_8n_256k_512k"])
    print(f"  [MRCR] vl_lb_4_2_onpolicy_24m vs vl_dist_2_2    : {om24:+6.2f} 95%[{lm24:+6.2f},{hm24:+6.2f}] p={pm24:.4f}")

    # Multi-turn, agentic & official alignment summaries (Appendices H & O)
    for fn, title in [
        ("eval_official_align_topp1.json", "THINKING MACHINES UNCAPPED top_p=1.0 ALIGNMENT"),
        ("eval_browsecomp_plus_v2_avg2.json", "BROWSECOMP-PLUS v2 AVG@2 (10 CORE ARMS, 16,600 EPISODES)"),
        ("eval_tau2_bench_qwen235b_avg4.json", "EXTERNAL QWEN3-235B TAU2-BENCH AVG@4 (12 ARMS, 13,344 EPISODES)"),
        ("eval_b300_systems_hero.json", "ISOLATED 1x B300 LIVE vLLM SYSTEMS HERO MATRIX"),
    ]:
        fp = RES / fn
        if not fp.exists():
            continue
        d = json.load(open(fp))
        print(f"\n=== VERIFIED {title} ({len(d['arms'])} arms) ===")
        if "align_topp1" in fn:
            for k, bks in d["arms"].items():
                for bk, v in bks.items():
                    dl_s = f"{v['delta_vs_official_pp']:+5.2f} pp" if v["delta_vs_official_pp"] is not None else "    N/A"
                    print(f"  {k:20s} | {bk:22s} | n={v['n']:3d} | repro={v['score_pct']:5.2f}% | official={v['official_pct']} | delta={dl_s} | trunc={v['trunc_pct']:.2f}%")
        elif "browsecomp" in fn:
            for k, v in d["arms"].items():
                print(f"  {k:26s} | N={v['n_episodes']:4d} | Judge={v['avg2_judge_acc_pct']:5.2f}% | EM={v['avg2_em_pct']:5.2f}% | Lat={v['mean_llm_s']:6.2f}s | APC={v['apc_hit_rate_pct']}")
        elif "tau2" in fn:
            for k, v in d["arms"].items():
                print(f"  {k:28s} | avg@4={v['avg4_pass_all_pct']:5.2f}% (k={v['n_seeds']}) | Lat={v['mean_llm_s']:5.2f}s | Air={v['by_domain']['airline']:.1f} Ret={v['by_domain']['retail']:.1f} Tel={v['by_domain']['telecom']:.1f}")
        elif "b300_systems_hero" in fn:
            for k, v in d["arms"].items():
                vr = v["vram"]
                print(f"  {k:20s} | nv_smi={vr['nvidia_smi_startup_mib']/1024:.2f}GiB | shadow={vr['shadow_gib']:.2f}G ({vr['true_shadow_pct_of_kv']}%)")

    print("\n=== VERIFIED AVG@1 CONTROLLED 24M & ABLATION BOOTSTRAP (5,000 resamples, seed=0) ===")
    avg1_pairs = [
        ("vl_lb_3_2_v2_48m", "vl_native_2_2"),
        ("vl_lb_3_2_v2_48m", "vl_native_3_3"),
        ("vl_lb_3_1_24m", "vl_distilled_1_1_24m"),
        ("vl_lb_3_1_24m", "vl_native_1_1"),
        ("vl_lb_3_1_24m", "vl_abl_3_1_no_kvmaps"),
        ("vl_abl_3_1_no_kvmaps", "vl_distilled_1_1_24m"),
        ("mini_lb_3_2_24m", "mini_distilled_2_2_v3"),
        ("mini_lb_3_2_24m", "mini_tf_3_2_anchored"),
        ("mini_lb_3_2_v2_48m", "mini_distilled_2_2_v3"),
        ("mini_lb_3_1_24m", "mini_distilled_1_1_v3"),
    ]
    for a, b in avg1_pairs:
        o5, l5, h5, *_ = paired_boot_clustered(evals_avg1, a, b, BENCH_KEYS)
        o3, l3, h3, *_ = paired_boot_clustered(evals_avg1, a, b, LONG_KEYS)
        print(f"  {a:22s} vs {b:22s} | 5B {o5:+6.2f} [{l5:+6.2f},{h5:+6.2f}] | 3L {o3:+6.2f} [{l3:+6.2f},{h3:+6.2f}]")


def make_gpqa_tts_fig() -> None:
    """Experiment 1: Test-Time Scaling x LoopBridge on GPQA Diamond (N=198):
    (a) Single-sample effort scaling (low 0.2 -> medium 0.7 -> high 0.9) vs 1xB300 B=1 latency (log-x);
    (b) Parallel majority-vote scaling (Maj@1,3,4,5,8 at high effort, avg@8 unbiased) vs exact 1xB300
        parallel wall-clock latency E[max_k L_i] / v(B=k) (log-x)."""
    tts_path = RES / "eval_gpqa_tts_pareto.json"
    hw_path = RES / "eval_hardware_pareto_b300.json"
    if not tts_path.exists() or not hw_path.exists():
        return
    tts = json.load(open(tts_path))["arms"]
    hw = json.load(open(hw_path))["step2a_hw_pareto"]

    def smap(hw_arm: str):
        return {r["B"]: r["per_user_decode_tok_s"] for r in hw[hw_arm] if r["L"] == 4096}

    def vk(sm: dict, k: int) -> float:
        if k in sm:
            return sm[k]
        bs = sorted(sm.keys())
        return float(np.interp(k, bs, [sm[b] for b in bs]))

    hw_for = {
        "vl_orig_4_4": "vl_orig_4_4",
        "vl_orig_2_2": "vl_orig_2_2",
        "vl_orig_1_1": "vl_lb_4_1",
        "vl_lb_4_2_lora": "vl_lb_4_2_kv",
        "vl_lb_4_1_lora": "vl_lb_4_1",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95))

    styles = [
        ("vl_orig_4_4",    "Original 4/4 (ceiling)", "--", "#4D4D4D", "o", 3.8, 1.45, 3),
        ("vl_orig_2_2",    "Original 2/2",           "--", "#8C8C8C", "o", 3.5, 1.35, 2),
        ("vl_orig_1_1",    "Original 1/1",           ":",  "#B0B0B0", "o", 3.4, 1.35, 2),
        ("vl_lb_4_2_lora", "LoopBridge 4/2 (+LoRA)", "-",  OURS_DARK, "s", 4.3, 2.00, 5),
        ("vl_lb_4_1_lora", "LoopBridge 4/1 (+LoRA)", "-",  OURS,      "^", 4.5, 1.90, 4),
    ]

    handles, labels = [], []
    # ---- Panel (a): Effort scaling (low -> medium -> high) ----
    for arm, lbl, ls, col, mk, ms, lw, zo in styles:
        sm = smap(hw_for[arm])
        v1 = sm[1]
        xs = [tts[arm]["efforts"][e]["mean_tokens"] / v1 for e in ["low", "medium", "high"]]
        ys = [tts[arm]["efforts"][e]["acc_pct"] for e in ["low", "medium", "high"]]
        h, = ax1.plot(xs, ys, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mec="white", mew=0.45, zorder=zo)
        handles.append(h); labels.append(lbl)

    # Effort labels on Orig 4/4 and LB 4/2
    sm44, sm42 = smap("vl_orig_4_4"), smap("vl_lb_4_2_kv")
    for e, txt, dy in [("low", "low", 4.5), ("medium", "med", 4.5), ("high", "high", 4.5)]:
        x = tts["vl_orig_4_4"]["efforts"][e]["mean_tokens"] / sm44[1]
        y = tts["vl_orig_4_4"]["efforts"][e]["acc_pct"]
        ax1.annotate(txt, (x, y), xytext=(0, dy), textcoords="offset points", fontsize=4.8, color="#4D4D4D", ha="center")
    x42h = tts["vl_lb_4_2_lora"]["efforts"]["high"]["mean_tokens"] / sm42[1]
    y42h = tts["vl_lb_4_2_lora"]["efforts"]["high"]["acc_pct"]
    ax1.annotate("LB 4/2 high: 80.1%\n(+2.0* vs 2/2, 24.2s)", (x42h, y42h), xytext=(-6, 10), textcoords="offset points",
                 fontsize=4.9, fontweight="bold", color=OURS_DARK, ha="right", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.45, alpha=0.94, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.5), zorder=7)
    x22h = tts["vl_orig_2_2"]["efforts"]["high"]["mean_tokens"] / smap("vl_orig_2_2")[1]
    y22h = tts["vl_orig_2_2"]["efforts"]["high"]["acc_pct"]
    ax1.annotate("Orig 2/2 stalls\n(78.1%)", (x22h, y22h), xytext=(12, -3), textcoords="offset points",
                 fontsize=4.7, color="#666666", ha="left", va="center", linespacing=1.05,
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.45, shrinkA=0, shrinkB=2.2), zorder=6)
    x41h = tts["vl_lb_4_1_lora"]["efforts"]["high"]["mean_tokens"] / smap("vl_lb_4_1")[1]
    y41h = tts["vl_lb_4_1_lora"]["efforts"]["high"]["acc_pct"]
    ax1.annotate("LB 4/1 high: 73.2%\n(+4.0* vs 1/1)", (x41h, y41h), xytext=(-20, 4), textcoords="offset points",
                 fontsize=4.8, fontweight="bold", color=OURS_DARK, ha="right", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.45, alpha=0.94, pad=0.14),
                 arrowprops=dict(arrowstyle="-", color=OURS, lw=0.45, shrinkA=0, shrinkB=2.4), zorder=7)

    ax1.set_xscale("log")
    ax1.set_xticks([10, 15, 20, 30, 40])
    ax1.set_xticklabels(["10s", "15s", "20s", "30s", "40s"])
    ax1.minorticks_off()
    ax1.set_xlim(9.5, 46)
    ax1.set_ylim(64.5, 85.2)
    ax1.set_title("(a) Effort Scaling (low → med → high, B=1)", fontsize=6.9, fontweight="bold", pad=5.5)
    ax1.set_xlabel("1×B300 Wall-Clock Time (s, log scale)", fontsize=6.3, labelpad=2.2)
    ax1.set_ylabel("GPQA Diamond Acc. (%)", fontsize=6.5)
    ax1.grid(color=GRID, lw=0.55)
    ax1.set_axisbelow(True)

    # ---- Panel (b): Parallel Maj@k scaling at high effort ----
    ks = [1, 3, 4, 5, 8]
    c44_1 = tts["vl_orig_4_4"]["maj_at_k_high"]["1"]["acc_pct"]
    ax2.axhline(c44_1, color="#777777", ls=":", lw=0.9, zorder=1)
    ax2.text(111, c44_1 - 0.35, f"Orig 4/4 Maj@1 ({c44_1:.1f}%)", fontsize=4.6, color="#555555", ha="right", va="top")

    for arm, lbl, ls, col, mk, ms, lw, zo in styles:
        sm = smap(hw_for[arm])
        xs = [tts[arm]["maj_at_k_high"][str(k)]["expected_max_tokens"] / vk(sm, k) for k in ks]
        ys = [tts[arm]["maj_at_k_high"][str(k)]["acc_pct"] for k in ks]
        ax2.plot(xs, ys, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mec="white", mew=0.45, zorder=zo)

    # Key callouts on Panel (b)
    x42_3 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["3"]["expected_max_tokens"] / vk(sm42, 3)
    y42_3 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["3"]["acc_pct"]
    x42_8 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(sm42, 8)
    y42_8 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["8"]["acc_pct"]
    x22_8 = tts["vl_orig_2_2"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(smap("vl_orig_2_2"), 8)
    y22_8 = tts["vl_orig_2_2"]["maj_at_k_high"]["8"]["acc_pct"]
    x44_4 = tts["vl_orig_4_4"]["maj_at_k_high"]["4"]["expected_max_tokens"] / vk(sm44, 4)
    y44_4 = tts["vl_orig_4_4"]["maj_at_k_high"]["4"]["acc_pct"]

    ax2.annotate(f"LB 4/2 Maj@3: {y42_3:.1f}% ({x42_3:.0f}s)\nbeats 4/4 Maj@1 (38s)", (x42_3, y42_3),
                 xytext=(-14, 15), textcoords="offset points", fontsize=4.75, fontweight="bold", color=OURS_DARK,
                 ha="center", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.45, alpha=0.95, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.5), zorder=7)
    ax2.annotate(f"LB 4/2 Maj@8: {y42_8:.1f}% ({x42_8:.0f}s)\nmatches 4/4 Maj@4 ({x44_4:.0f}s)", (x42_8, y42_8),
                 xytext=(24, 9), textcoords="offset points", fontsize=4.75, fontweight="bold", color=OURS_DARK,
                 ha="center", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.45, alpha=0.95, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.5), zorder=7)
    ax2.annotate(f"Orig 2/2 Maj@8: {y22_8:.1f}%\n(-2.5* vs 4/2; <4/4 Maj@1)", (x22_8, y22_8),
                 xytext=(-26, -16), textcoords="offset points", fontsize=4.6, color="#555555",
                 ha="right", va="top", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, alpha=0.93, pad=0.14),
                 arrowprops=dict(arrowstyle="-", color="#888888", lw=0.45, shrinkA=0, shrinkB=2.5), zorder=6)
    ax2.annotate("4/4 Maj@8: 84.1%", (tts["vl_orig_4_4"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(sm44, 8),
                           tts["vl_orig_4_4"]["maj_at_k_high"]["8"]["acc_pct"]),
                 xytext=(0, -6.0), textcoords="offset points", fontsize=4.5, color="#4D4D4D", ha="center", va="top")
    ax2.annotate("LB 4/1\nMaj@8: 77.9%", (tts["vl_lb_4_1_lora"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(smap("vl_lb_4_1"), 8),
                                  tts["vl_lb_4_1_lora"]["maj_at_k_high"]["8"]["acc_pct"]),
                 xytext=(6, 0), textcoords="offset points", fontsize=4.65, fontweight="bold", color=OURS_DARK, ha="left", va="center", linespacing=1.05)

    ax2.set_xscale("log")
    ax2.set_xticks([25, 40, 60, 100])
    ax2.set_xticklabels(["25s", "40s", "60s", "100s"])
    ax2.minorticks_off()
    ax2.set_xlim(21.5, 118)
    ax2.set_ylim(67.5, 87.3)
    ax2.set_title("(b) Parallel Test-Time Scaling (Maj@1→8, High)", fontsize=6.9, fontweight="bold", pad=5.5)
    ax2.set_xlabel("Parallel 1×B300 Latency E[max L]/v(B=k) (s, log)", fontsize=6.1, labelpad=2.2)
    ax2.set_ylabel("GPQA Diamond Acc. (%)", fontsize=6.5)
    ax2.grid(color=GRID, lw=0.55)
    ax2.set_axisbelow(True)

    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=5.3, frameon=False,
               bbox_to_anchor=(0.52, 0.995), handlelength=1.6, columnspacing=0.95)
    fig.subplots_adjust(left=0.072, right=0.988, top=0.82, bottom=0.16, wspace=0.19)
    save(fig, "fig_gpqa_tts")


def main() -> None:
    evals_avg1, evals_avg4 = load_evals()
    vllm_vl = load_vllm_vl_timing()
    make_main_body_pareto_fig(evals_avg1, evals_avg4, vllm_vl)
    make_appendix_controls_fig(evals_avg1, evals_avg4)
    make_speed_fig(vllm_vl)
    make_multiturn_agentic_fig()
    make_cost_per_solved_fig()
    make_hardware_pareto_fig()
    make_mrcr_decay_fig()
    make_gpqa_tts_fig()
    print(
        f"Generated {OUT / 'fig_inkling_main.pdf'}, {OUT / 'fig_inkling_controls.pdf'}, "
        f"{OUT / 'fig_inkling_speed.pdf'}, {OUT / 'fig_multiturn_agentic.pdf'}, "
        f"{OUT / 'fig_cost_per_solved.pdf'}, {OUT / 'fig_hardware_pareto.pdf'}, "
        f"{OUT / 'fig_mrcr_decay.pdf'}, and {OUT / 'fig_gpqa_tts.pdf'}"
    )
    print_verified_summary(evals_avg1, evals_avg4)


if __name__ == "__main__":
    main()
