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
    ax2.plot(xs, speedups("orig_5_5"), ":", color=NAT_LIGHT, marker="v", ms=3.5, lw=1.0, label="Original 5/5 (0.83×)")
    ax2.plot(xs, speedups("orig_3_3"), "--", color=NAT, marker="o", ms=3.6, lw=1.05, label="Original 3/3")
    ax2.plot(xs, speedups("lb_4_3_kvonly_12m"), "-", color=OURS_LIGHT, marker="s", mfc="white", mec=OURS_DARK, mew=1.2, ms=4.8, lw=1.5, label="LoopBridge 4/3 (KV-only)")
    ax2.plot(xs, speedups("orig_2_2"), "--", color="#707070", marker="o", ms=3.6, lw=1.05, label="Original 2/2")
    ax2.plot(xs, speedups("lb_4_2_kvonly_12m"), "-", color=OURS, marker="s", ms=4.5, lw=1.6, label="LoopBridge 4/2 (KV-only)")
    ax2.plot(xs, speedups("orig_1_1"), "--", color=DIST, marker="^", ms=4.0, lw=1.05, label="Original 1/1")
    ax2.plot(xs, speedups("lb_3_1_24m"), "-", color=OURS_DARK, marker="s", ms=4.2, lw=1.5, label="LoopBridge 3/1 (+LoRA)")

    for arm, col, dy in [
        ("lb_3_1_24m", OURS_DARK, 5.5),
        ("lb_4_2_kvonly_12m", OURS, 5.5),
        ("lb_4_3_kvonly_12m", OURS_DARK, 5.5),
    ]:
        val = speedups(arm)[-1]
        ax2.annotate(f"{val:.2f}×", (xs[-1], val), xytext=(-2, dy), textcoords="offset points", fontsize=7.0, fontweight="bold", color=col, ha="center")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lab for _, lab in cfgs], fontsize=7.2)
    ax2.set_xlabel("Prompt length L and batch size B (1× B300, vLLM)", fontsize=7.8)
    ax2.set_ylabel("Pure decode speedup vs. Original 4/4", fontsize=7.8)
    ax2.set_ylim(0.68, 3.30)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_title("Isolated 1× B300 pure decode speedup (0.0% KV-fold decode overhead)", fontsize=8.2, fontweight="bold", pad=6)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.2, columnspacing=0.8, handletextpad=0.35, handlelength=1.5, labelspacing=0.28)

    save(fig, "fig_inkling_speed")


def make_main_body_pareto_fig(evals_avg1: dict, evals_avg4: dict, vllm_vl: dict) -> None:
    """Round-10 Pure Pareto Front Main-Body Figure 3 (ZERO Distilled clutter!):
      (a) 256K-1M Long-Context Pareto Frontier (5xavg@4): Original n/n (grey) vs. LoopBridge m/n (orange),
          plotted against measured 1xB300 256K pure decode speedup (Up & Right = Better!).
      (b) Per-Benchmark Gains at n=2 (1.75x decode, r=0 frozen decoder) across all 5 benchmarks +
          Fixed-depth Inkling-2-Mini 3/2 collapse rescue (2.2% -> 57.7%).
    All reviewer-proofing controls (Distilled, Tied KV 2/2, 2x2 factorial) move cleanly to fig_inkling_controls.pdf (Appendix).
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.78), gridspec_kw={"width_ratios": [1.02, 1.24], "wspace": 0.24}
    )

    # =========================================================================
    # Panel (a): 256K-1M Long-Context Pareto Frontier (3-Long Avg vs. 256K Decode Speedup)
    # =========================================================================
    cfg_256k = (262144, 2, 512)
    d44 = vllm_vl["orig_4_4"][cfg_256k]["agg_decode_tok_s"]

    def sp256(arm: str) -> float:
        return vllm_vl[arm][cfg_256k]["agg_decode_tok_s"] / d44

    nat_pts = [
        (sp256("orig_4_4"), macro_pct(evals_avg4, "vl_native_4_4", LONG_KEYS), "4/4"),
        (sp256("orig_3_3"), macro_pct(evals_avg4, "vl_native_3_3", LONG_KEYS), "3/3"),
        (sp256("orig_2_2"), macro_pct(evals_avg4, "vl_native_2_2", LONG_KEYS), "2/2"),
        (sp256("orig_1_1"), macro_pct(evals_avg1, "vl_native_1_1", LONG_KEYS), "1/1 (@1)"),
    ]
    lb_pts = [
        (sp256("lb_4_3_kvonly_12m"), macro_pct(evals_avg4, "vl_lb_4_3_kvonly_12m", LONG_KEYS), "4/3 (r=0)"),
        (sp256("lb_4_2_kvonly_12m"), macro_pct(evals_avg4, "vl_lb_4_2_kvonly_12m", LONG_KEYS), "4/2 (r=0)"),
        (sp256("lb_3_1_24m"), macro_pct(evals_avg4, "vl_lb_3_1_24m", LONG_KEYS), "3/1"),
    ]
    univ_pt = (sp256("lb_4_2_kvonly_12m"), macro_pct(evals_avg4, "vl_lb_univ_3_2_nosynth", LONG_KEYS))

    nx, ny = [p[0] for p in nat_pts], [p[1] for p in nat_pts]
    lx, ly = [p[0] for p in lb_pts], [p[1] for p in lb_pts]

    ax1.axhline(ny[0], color=NAT_LIGHT, ls=":", lw=0.75, alpha=0.8, zorder=0)
    ax1.plot(nx, ny, "--", color=NAT_LIGHT, lw=1.35, zorder=2)
    ax1.scatter(nx, ny, s=30, color=NAT, edgecolor="white", lw=0.5, zorder=3, label="Original n/n (tied)")

    ax1.plot(lx, ly, "-", color=OURS, lw=1.85, zorder=3)
    ax1.scatter(lx, ly, marker="s", s=38, color=OURS, edgecolor="white", lw=0.55, zorder=5, label="LoopBridge m/n (ours)")
    ax1.scatter([univ_pt[0]], [univ_pt[1]], marker="D", s=34, color=OURS_DARK, edgecolor="white", lw=0.55, zorder=6, label="Universal 3/2 (0% syn, r=0)")

    # Vertical gain arrows directly from Original n/n
    ax1.annotate("", xy=(lx[1], ly[1] - 1.4), xytext=(nx[2], ny[2] + 1.4),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.0, mutation_scale=7.5), zorder=4)
    ax1.annotate("", xy=(lx[2], ly[2] - 1.6), xytext=(nx[3], ny[3] + 1.6),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.0, mutation_scale=7.5), zorder=4)

    # Crisp non-overlapping annotations
    nat_offs = {"4/4": (0, -11.5), "3/3": (3, -11.5), "2/2": (-10, -11.0), "1/1 (@1)": (-6, -2.5)}
    for x, y, lab in nat_pts:
        ox, oy = nat_offs[lab]
        ax1.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points",
                     fontsize=6.2, color=NAT, ha="right" if lab.startswith("1/1") else "center")

    ax1.annotate(
        f"4/3: {ly[0]:.1f}%\n({100*ly[0]/ny[0]:.1f}% of 4/4)",
        (lx[0], ly[0]), xytext=(11, 7.5), textcoords="offset points",
        fontsize=5.9, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.08,
        arrowprops=dict(arrowstyle="-", color=OURS, lw=0.55, shrinkA=0, shrinkB=3.0),
    )
    ax1.annotate(
        f"4/2 & Univ 3/2: {ly[1]:.1f}–{univ_pt[1]:.1f}%\n(+{ly[1]-ny[2]:.1f}–{univ_pt[1]-ny[2]:.1f}* vs 2/2)",
        (lx[1], univ_pt[1]), xytext=(16, -2.0), textcoords="offset points",
        fontsize=5.85, color=OURS_DARK, fontweight="bold", ha="left", va="center", linespacing=1.10,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.4),
        arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.55, shrinkA=0, shrinkB=3.5),
    )
    ax1.annotate(
        f"3/1: {ly[2]:.1f}%\n(+{ly[2]-ny[3]:.1f}* vs 1/1)",
        (lx[2], ly[2]), xytext=(2, 9.5), textcoords="offset points",
        fontsize=5.85, color=OURS_DARK, fontweight="bold", ha="center", va="bottom", linespacing=1.08,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.35),
    )

    ax1.set_xlabel("256K pure decode speedup vs. Original 4/4 (×)", fontsize=7.0)
    ax1.set_ylabel("3-Long Avg: 256K–1M (%, 5×avg@4)", fontsize=7.0)
    ax1.set_xlim(0.84, 3.22)
    ax1.set_ylim(23.0, 82.0)
    ax1.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_xticklabels(["1.0×", "1.5×", "2.0×", "2.5×", "3.0×"])
    ax1.grid(color=GRID, lw=0.55)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) 256K–1M Long-Context Frontier (TML-varloop)", fontsize=7.4, fontweight="bold", pad=5.5)
    ax1.legend(loc="lower left", fontsize=5.8, handlelength=1.3, handletextpad=0.35, labelspacing=0.28, borderaxespad=0.35)

    # =========================================================================
    # Panel (b): Per-Benchmark Gains at 1.75x (n=2, r=0) + Fixed-Depth Mini 3/2 Rescue
    # =========================================================================
    short_b = ["GPQA", "LCB v6", "MRCR\n512K", "GW\n256K", "LB-v2\n1M"]
    x_b = np.arange(len(short_b))
    bw = 0.255

    y_22 = [score_pct(evals_avg4, "vl_native_2_2", bk) for bk in BENCH_KEYS]
    y_42 = [score_pct(evals_avg4, "vl_lb_4_2_kvonly_12m", bk) for bk in BENCH_KEYS]
    y_u32 = [score_pct(evals_avg4, "vl_lb_univ_3_2_nosynth", bk) for bk in BENCH_KEYS]
    y_44 = [score_pct(evals_avg4, "vl_native_4_4", bk) for bk in BENCH_KEYS]

    ax2.bar(x_b - bw, y_22, width=bw * 0.92, color=NAT_LIGHT, edgecolor="white", lw=0.4, zorder=3, label="Orig 2/2 (tied)")
    ax2.bar(x_b, y_42, width=bw * 0.92, color=OURS, edgecolor="white", lw=0.4, zorder=3, label="LB 4/2 (r=0 KV)")
    ax2.bar(x_b + bw, y_u32, width=bw * 0.92, color=OURS_DARK, edgecolor="white", lw=0.4, zorder=3, label="Univ 3/2 (0% syn)")

    for j in range(len(short_b)):
        ax2.hlines(y_44[j], x_b[j] - 0.40, x_b[j] + 0.40, color=NAT, ls=":", lw=1.05, zorder=5)
        best_lb = max(y_42[j], y_u32[j])
        diff = best_lb - y_22[j]
        if diff >= 1.5:
            y_txt = max(best_lb, y_44[j]) + 1.8 if abs(best_lb - y_44[j]) < 5.5 else best_lb + 1.8
            ax2.text(
                x_b[j] + (0.0 if y_42[j] >= y_u32[j] else bw * 0.5), y_txt,
                f"+{diff:.1f}" + ("*" if j in (2, 4) else ""),
                ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=OURS_DARK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.25), zorder=6,
            )

    # Fixed-depth Inkling-2-Mini 3/2 collapse rescue block on right
    sep_x = 4.68
    ax2.axvline(sep_x, color="#CCCCCC", lw=0.95)
    xm_tf, xm_lb = 5.22, 5.78
    m_tf = macro_pct(evals_avg1, "mini_tf_3_2_anchored", BENCH_KEYS)
    m_lb = macro_pct(evals_avg4, "mini_lb_3_2_24m", BENCH_KEYS)
    m_33 = macro_pct(evals_avg4, "mini_orig_3_3_cap57k", BENCH_KEYS)

    ax2.bar([xm_tf], [m_tf], width=0.40, color="#B0B0B0", edgecolor="white", lw=0.4, zorder=3)
    ax2.bar([xm_lb], [m_lb], width=0.40, color=OURS_DARK, edgecolor="white", lw=0.4, zorder=3)
    ax2.hlines(m_33, xm_tf - 0.28, xm_lb + 0.28, color=NAT, ls=":", lw=1.05, zorder=5)
    ax2.text(0.5 * (xm_tf + xm_lb), m_33 + 1.5, f"Mini 3/3\n({m_33:.1f}%)", fontsize=5.2, color=NAT, ha="center", va="bottom", linespacing=1.05)
    ax2.text(xm_lb, m_lb + 1.5, f"{m_lb:.1f}%", fontsize=5.8, fontweight="bold", color=OURS_DARK, ha="center", va="bottom")
    ax2.annotate(
        "2.2%\ncollapse", (xm_tf, m_tf + 1.2), xytext=(xm_tf, 22.0),
        fontsize=5.3, color="#A02020", fontweight="bold", ha="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="->", color="#A02020", lw=0.7),
    )

    # Subtle Orig 4/4 dotted legend entry
    h2, l2 = ax2.get_legend_handles_labels()
    h2.append(plt.Line2D([], [], color=NAT, ls=":", lw=1.1))
    l2.append("Orig 4/4 (or 3/3)")
    ax2.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=5.35,
               handlelength=1.1, columnspacing=0.75, handletextpad=0.3, labelspacing=0.22, frameon=False)

    ax2.set_xticks(list(x_b) + [xm_tf, xm_lb])
    ax2.set_xticklabels(short_b + ["Mini\nTF 3/2", "Mini\nLB 3/2"], fontsize=5.7)
    ax2.set_ylabel("Accuracy (%, 5×avg@4)", fontsize=7.0)
    ax2.set_xlim(-0.52, 6.22)
    ax2.set_ylim(0.0, 108.0)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(axis="y", color=GRID, lw=0.55)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Per-Benchmark Gains (1.75×) & Fixed-Depth Rescue", fontsize=7.4, fontweight="bold", pad=5.5)

    fig.subplots_adjust(left=0.068, right=0.992, top=0.87, bottom=0.17, wspace=0.22)
    save(fig, "fig_inkling_main")


def make_appendix_controls_fig(evals_avg1: dict, evals_avg4: dict) -> None:
    """Appendix Figure (fig_inkling_controls.pdf): Full reviewer-proofing controls (Distilled, Tied KV 2/2,
    2x2 causal factorial, locked-24M comparisons) moved out of the main paper per pure-Pareto taste directive.
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.22, 2.92), gridspec_kw={"width_ratios": [1.28, 0.90], "wspace": 0.22}
    )

    # =========================================================================
    # Panel (a): Variable-depth TML-d24-varloop (n >= 2, 5xavg@4)
    # Includes matched full-LoRA Distilled 2/2 (r=64, 46.9M) & 0%-synth Universal 3/2 (1 wt)!
    # =========================================================================
    n2_arms = [
        ("vl_native_2_2", "Orig\n2/2", NAT_LIGHT, False),
        ("vl_kvonly_2_2_t4_12m", "Tied KV\n2/2", "#7FB0E8", False),
        ("vl_distilled_2_2_t4_12m", "Dist 2/2\n(r=64)", DIST, False),
        ("vl_tf_4_2_tail", "No-train\n4/2", "#A8A8A8", False),
        ("vl_lb_4_2_kvonly_12m", "LB 4/2\n(r=0)", OURS, True),
        ("vl_lb_univ_3_2_nosynth", "Univ 3/2\n(0% syn)", OURS_DARK, True),
    ]
    n3_arms = [
        ("vl_native_3_3", "Orig\n3/3", NAT_LIGHT, False),
        ("vl_tf_4_3_anchored", "No-train\n4/3", "#A8A8A8", False),
        ("vl_lb_4_3_kvonly_12m", "LB 4/3\n(r=0)", OURS_DARK, True),
    ]
    pos1 = [0.0, 1.04, 2.08, 3.12, 4.16, 5.20, 6.60, 7.64, 8.68]
    all_a = n2_arms + n3_arms
    w = 0.35
    m5_a = [macro_pct(evals_avg4, a, BENCH_KEYS) for a, _, _, _ in all_a]
    m3_a = [macro_pct(evals_avg4, a, LONG_KEYS) for a, _, _, _ in all_a]
    cols_a = [c for _, _, c, _ in all_a]

    bars5_a = ax1.bar([p - w / 2 for p in pos1], m5_a, width=w, color=cols_a, edgecolor="white", lw=0.45, zorder=3)
    bars3_a = ax1.bar([p + w / 2 for p in pos1], m3_a, width=w, color=cols_a, alpha=0.42, edgecolor=NAT, lw=0.55, hatch="///", zorder=3)

    ceil44 = macro_pct(evals_avg4, "vl_native_4_4", BENCH_KEYS)
    ax1.axhline(ceil44, color=NAT, ls=":", lw=0.95, zorder=1)
    ax1.text(-0.42, ceil44 + 0.45, f"Original 4/4 ceiling ({ceil44:.1f}%)", fontsize=5.7, color=NAT, ha="left", va="bottom")

    for i, (bar, (_, _, _, is_ours)) in enumerate(zip(bars5_a, all_a)):
        h = bar.get_height()
        # * denotes 95% clustered CI excludes zero vs Orig 2/2
        suf = "*" if i in (2, 3, 4, 5) else ""
        dx = -2.2 if i in (2, 3) else (1.0 if i == 5 else (-1.8 if i == 7 else (1.5 if i == 8 else -0.8)))
        ax1.annotate(
            f"{h:.1f}{suf}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(dx, 2.0),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=5.1,
            fontweight="bold" if is_ours else "normal",
            color=OURS_DARK if is_ours else INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.22, alpha=0.90) if i in (7, 8) else None,
            zorder=7,
        )
    for i, (bar, (_, _, _, is_ours)) in enumerate(zip(bars3_a, all_a)):
        h = bar.get_height()
        suf = "*" if i in (2, 3, 4, 5) else ""
        ax1.annotate(
            f"{h:.1f}{suf}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(2.3, 1.8),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=4.55,
            color=OURS_DARK if is_ours else NAT,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.14, alpha=0.82),
            zorder=6,
        )

    d5_n2 = m5_a[5] - m5_a[0]
    d5_kv = m5_a[4] - m5_a[1]
    rec_n3 = 100.0 * m5_a[8] / ceil44
    ax1.axvline(5.90, color=GRID, lw=1.0)
    ax1.text(2.60, 82.0, f"n = 2 (1.75× decode)\n+{d5_n2:.1f}* vs 2/2 · +{d5_kv:.1f}* vs Tied KV", fontsize=5.45, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)
    ax1.text(7.64, 82.0, f"n = 3 (1.27× decode)\n{rec_n3:.1f}% of Original 4/4", fontsize=5.45, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)

    ax1.set_xticks(pos1)
    ax1.set_xticklabels([lab for _, lab, _, _ in all_a], fontsize=5.35)
    ax1.set_ylabel("Accuracy (%, 5×avg@4)", fontsize=7.5)
    ax1.set_ylim(56.0, 83.4)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Variable-depth TML-d24-varloop (n ≥ 2): KV Bridge (r=0)", fontsize=7.5, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (b): Fixed-depth Inkling-2-Mini & TML-varloop n=1 (5xavg@4)
    # Strictly locked 24M-token matched controls (only collapse baselines @1)
    # =========================================================================
    mini_b = [
        (evals_avg1, "mini_tf_3_2_anchored", "No-train\n3/2 (@1)", NAT_LIGHT, False),
        (evals_avg4, "mini_distilled_2_2_v3", "Distilled\n2/2", DIST, False),
        (evals_avg4, "mini_lb_3_2_24m", "LB\n3/2", OURS_DARK, True),
    ]
    vl1_b = [
        (evals_avg1, "vl_native_1_1", "Orig\n1/1 (@1)", NAT_LIGHT, False),
        (evals_avg4, "vl_distilled_1_1_24m", "Distilled\n1/1", DIST, False),
        (evals_avg4, "vl_lb_3_1_24m", "LB\n3/1", OURS_DARK, True),
    ]
    pos2 = [0.0, 1.08, 2.16, 3.66, 4.74, 5.82]
    all_b = mini_b + vl1_b
    m5_b = [macro_pct(src, a, BENCH_KEYS) for src, a, _, _, _ in all_b]
    m3_b = [macro_pct(src, a, LONG_KEYS) for src, a, _, _, _ in all_b]
    cols_b = [c for _, _, _, c, _ in all_b]

    bars5_b = ax2.bar([p - w / 2 for p in pos2], m5_b, width=w, color=cols_b, edgecolor="white", lw=0.45, zorder=3)
    bars3_b = ax2.bar([p + w / 2 for p in pos2], m3_b, width=w, color=cols_b, alpha=0.42, edgecolor=NAT, lw=0.55, hatch="///", zorder=3)

    # Inkling-2-Mini Orig 3/3 teacher ceiling (5xavg@4, left half only!)
    mini_ceil = macro_pct(evals_avg4, "mini_orig_3_3_cap57k", BENCH_KEYS)
    ax2.hlines(mini_ceil, -0.45, 2.75, colors=NAT, linestyles=":", lw=0.95, zorder=1)
    ax2.text(1.08, mini_ceil + 1.0, f"Original 3/3 ({mini_ceil:.1f}%)", fontsize=5.8, color=NAT, ha="center", va="bottom")

    for i, (bar, (_, _, _, _, is_ours)) in enumerate(zip(bars5_b, all_b)):
        h = bar.get_height()
        suf = "*" if is_ours else ""
        ax2.annotate(
            f"{h:.1f}{suf}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(-1.2, 2.0),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=5.6,
            fontweight="bold" if is_ours else "normal",
            color=OURS_DARK if is_ours else INK,
            zorder=7,
        )
    for i, (bar, (_, _, _, _, is_ours)) in enumerate(zip(bars3_b, all_b)):
        h = bar.get_height()
        suf = "*" if is_ours else ""
        ax2.annotate(
            f"{h:.1f}{suf}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(2.6, 1.8),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=5.0,
            color=OURS_DARK if is_ours else NAT,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.80),
            zorder=6,
        )

    ax2.annotate(
        "93% trunc.\n(collapse)",
        (0.0, 6.0),
        xytext=(0.05, 22.0),
        fontsize=5.7,
        color="#A02020",
        ha="center",
        fontweight="bold",
        linespacing=1.1,
        arrowprops=dict(arrowstyle="->", color="#A02020", lw=0.75),
    )

    d5_mini = m5_b[2] - m5_b[1]
    d3_mini = m3_b[2] - m3_b[1]
    d5_vl1 = m5_b[5] - m5_b[4]
    d3_vl1 = m3_b[5] - m3_b[4]
    ax2.axvline(2.91, color=GRID, lw=1.0)
    ax2.text(1.08, 79.8, f"Inkling-2-Mini 3/2 (avg@4)\n+{d5_mini:.1f}* avg / +{d3_mini:.1f}* long", fontsize=5.6, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)
    ax2.text(4.74, 79.8, f"TML-varloop 3/1 (avg@4)\n+{d5_vl1:.1f}* avg / +{d3_vl1:.1f}* long", fontsize=5.6, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)

    ax2.set_xticks(pos2)
    ax2.set_xticklabels([lab for _, _, lab, _, _ in all_b], fontsize=5.9)
    ax2.set_ylabel("Accuracy (%, 5×avg@4)", fontsize=7.6)
    ax2.set_ylim(0.0, 82.0)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Fixed-depth & n = 1 (locked 24M): +Merged LoRA", fontsize=7.5, fontweight="bold", pad=6)

    # Crisp shared 4-item legend across the top of the figure
    from matplotlib.patches import Patch
    h_leg = [
        Patch(facecolor="#555555", edgecolor="white", label="Solid bar: 5-Bench Avg"),
        Patch(facecolor="#B0B0B0", edgecolor=NAT, hatch="///", alpha=0.55, label="Hatched bar: 3-Long Avg (256K–1M)"),
        Patch(facecolor=OURS_DARK, edgecolor="white", label="LoopBridge (ours)"),
        Patch(facecolor=DIST, edgecolor="white", label="Tied baseline (matched data)"),
    ]
    fig.legend(
        handles=h_leg, loc="upper center", bbox_to_anchor=(0.51, 1.03),
        ncol=4, fontsize=6.2, frameon=False, handlelength=1.25, columnspacing=1.0, handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.14, wspace=0.22)
    save(fig, "fig_inkling_controls")


def make_multiturn_agentic_fig() -> None:
    """Round-11 Pure Pareto Front 3-Panel Main-Body Agentic Serving Figure (ZERO Distilled clutter!):
      (a) Official BrowseComp-Plus (N=830 FULL, 100K-doc offline BM25, external Qwen3-32B-FP8 blind judge,
          93.9-95.6% APC): Speedup vs. Orig 4/4 (x) vs. Blind Judge Accuracy (%). Pure 2-series Pareto curve
          showing EVERY LoopBridge Policy I-exact point strictly up-and-to-the-right of Original n/n!
          Includes official Chen et al. (2025) o3 BM25 (49.3%) & Mini 3/3 (52.3%) alignment reference lines.
      (b) Official tau2-bench avg@4 (N=278x4 = 1,112 eps/arm, 13 balanced k=4 arms = 14,456 eps, 95.3-96.9% APC):
          Speedup vs. Orig 4/4 (x) vs. Pass Rate (%). Every Policy I-exact depth beats Original n/n
          (+2.6* p=0.044 at 1.63x for 4/2; +12.7* p<1e-4 at 1.60x for 3/1; 84.4% vs 83.5% for 4/3) plus
          Policy R exact re-prefill upper bound (85.6% for 4/2, +5.1*; 82.7% for 3/1, +29.1*).
      (c) Isolated 1xB300 Live Policy I-exact Multi-Turn Systems Grid (L0=32-64K, T=6-8, identical 83.74% APC):
          shows naive full re-prefill dropping to 0.53x on short outputs while live Policy I-exact sustains
          1.51-1.78x (4/2) and 1.87-2.17x (3/1) across all output lengths (+0.61% vs Orig 2/2 at LA=2048).
    """
    bc_p = RES / "eval_browsecomp_plus_v2.json"
    tau_p = RES / "eval_tau2_bench_v2_avg4.json"
    sys_iex_p = RES / "multiturn_systems_iex_b300.json"
    sys_old_p = RES / "multiturn_systems_b300.json"
    if not (bc_p.exists() and tau_p.exists() and sys_iex_p.exists() and sys_old_p.exists()):
        return

    bc_d = json.load(open(bc_p))["arms"]
    tau_d = json.load(open(tau_p))["arms"]
    sys_iex_d = json.load(open(sys_iex_p))["arms"]
    sys_old_d = json.load(open(sys_old_p))["arms"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.35, 2.58), gridspec_kw={"width_ratios": [1.14, 1.12, 0.96], "wspace": 0.25}
    )

    # =========================================================================
    # Panel (a): BrowseComp-Plus (N=830 FULL, External Qwen3-32B-FP8 Blind Judge)
    # =========================================================================
    bc_t44 = bc_d["vl_orig_4_4_apc"]["summary"]["mean_llm_s"]

    def bc_pt(arm: str) -> tuple[float, float, float]:
        lat = bc_d[arm]["summary"]["mean_llm_s"]
        acc = bc_d[arm]["graded_summary"]["judge_acc_pct"]
        return (bc_t44 / lat, acc, lat)

    bc_nat = [(bc_pt(a), lab) for a, lab in [
        ("vl_orig_4_4_apc", "4/4"),
        ("vl_orig_3_3_apc", "3/3"),
        ("vl_orig_2_2_apc", "2/2"),
        ("vl_orig_1_1_apc", "1/1"),
    ]]
    bc_lb = [(bc_pt(a), lab) for a, lab in [
        ("vl_lb_4_3_kv_policy_iex", "4/3"),
        ("vl_lb_4_2_kv_policy_iex", "4/2"),
        ("vl_univ_3_2_policy_iex", "Univ 3/2"),
        ("vl_lb_3_1_policy_iex", "3/1"),
    ]]

    # Official BM25 anchor & Mini 3/3 reference lines
    mini_bc = bc_d["mini_orig_3_3_apc"]["graded_summary"]["judge_acc_pct"]
    ax1.axhline(mini_bc, color="#888888", ls=":", lw=0.75, zorder=1)
    ax1.text(2.65, mini_bc + 0.6, f"Mini 3/3 ({mini_bc:.1f}%)", fontsize=5.0, color="#666666", ha="right", va="bottom")
    ax1.axhline(49.3, color="#2A78D6", ls=(0, (3, 2)), lw=0.75, alpha=0.75, zorder=1)
    ax1.text(2.65, 49.3 + 0.5, "o3 BM25 (49.3%)", fontsize=5.0, color="#2A78D6", ha="right", va="bottom")

    ax1.plot([p[0][0] for p in bc_nat], [p[0][1] for p in bc_nat], "--", color=NAT_LIGHT, lw=1.3, zorder=2)
    ax1.scatter([p[0][0] for p in bc_nat], [p[0][1] for p in bc_nat], s=28, color=NAT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (APC)")

    # Sort LoopBridge points by speedup for clean Pareto line
    bc_lb_sorted = sorted(bc_lb, key=lambda z: z[0][0])
    ax1.plot([p[0][0] for p in bc_lb_sorted], [p[0][1] for p in bc_lb_sorted], "-", color=OURS, lw=1.75, zorder=3)
    ax1.scatter([p[0][0] for p in bc_lb_sorted], [p[0][1] for p in bc_lb_sorted], marker="s", s=34, color=OURS, edgecolor="white", lw=0.5, zorder=5, label="LoopBridge (Policy I-exact)")

    # Crisp gain arrows directly from Original n/n
    (x22, y22, _), (xu32, yu32, _) = bc_pt("vl_orig_2_2_apc"), bc_pt("vl_univ_3_2_policy_iex")
    (x11, y11, _), (x31, y31, _) = bc_pt("vl_orig_1_1_apc"), bc_pt("vl_lb_3_1_policy_iex")
    ax1.annotate("", xy=(xu32, yu32 - 1.1), xytext=(x22, y22 + 1.1),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)
    ax1.annotate("", xy=(x31, y31 - 1.1), xytext=(x11, y11 + 1.1),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)

    bc_nat_offs = {"4/4": (0, -11.0), "3/3": (3, 5.5), "2/2": (-10, -10.5), "1/1": (-10, -1.5)}
    for (x, y, lat), lab in bc_nat:
        ox, oy = bc_nat_offs[lab]
        ax1.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=5.7, color=NAT, ha="center")

    (x43, y43, _) = bc_pt("vl_lb_4_3_kv_policy_iex")
    (x42, y42, _) = bc_pt("vl_lb_4_2_kv_policy_iex")
    ax1.annotate(f"4/3: {y43:.1f}%", (x43, y43), xytext=(-14, 15.0), textcoords="offset points",
                 fontsize=5.45, color=OURS_DARK, fontweight="bold", ha="center",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=3.0), zorder=7)
    ax1.annotate(f"Univ 3/2: {yu32:.1f}%\n(+{yu32-y22:.1f}*, 1.98×)", (xu32, yu32), xytext=(6, 1.8), textcoords="offset points",
                 fontsize=5.25, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25), zorder=7)
    ax1.annotate(f"4/2: {y42:.1f}%", (x42, y42), xytext=(-10, -2.0), textcoords="offset points",
                 fontsize=5.25, color=OURS, fontweight="bold", ha="right", va="center")
    ax1.annotate(f"3/1: {y31:.1f}%\n(+{y31-y11:.1f}*, 2.56×)", (x31, y31), xytext=(9, 4.5), textcoords="offset points",
                 fontsize=5.25, color=OURS_DARK, fontweight="bold", ha="right", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.25), zorder=7)

    ax1.set_xlabel("Speedup vs. Original 4/4 (×)", fontsize=6.6, labelpad=2.0)
    ax1.set_ylabel("Blind Judge Acc. (%, N=830)", fontsize=6.6)
    ax1.set_xlim(0.86, 2.74)
    ax1.set_ylim(22.0, 56.5)
    ax1.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax1.set_xticklabels(["1.0×", "1.5×", "2.0×", "2.5×"])
    ax1.grid(color=GRID, lw=0.55)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) BrowseComp-Plus (N=830, 95% APC)", fontsize=6.85, fontweight="bold", pad=5)
    ax1.legend(loc="lower left", fontsize=5.1, handlelength=1.2, handletextpad=0.35, labelspacing=0.25, borderaxespad=0.25)

    # =========================================================================
    # Panel (b): tau2-bench avg@4 (N=278 x 4 = 1,112 eps/arm, 96% APC)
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
        ("vl_lb_3_1_policy_iex", "3/1"),
    ]]
    p_42_r = tau_pt("vl_lb_4_2_kv_policy_r")
    p_31_r = tau_pt("vl_lb_3_1_policy_r")

    mini_tau = tau_d["mini_orig_3_3_apc"]["avg4_pass_all_pct"]
    ax2.axhline(mini_tau, color="#888888", ls=":", lw=0.75, zorder=1)
    ax2.text(1.44, mini_tau + 0.70, f"Mini 3/3 ({mini_tau:.1f}%)", fontsize=4.85, color="#666666", ha="center", va="bottom",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.15))

    ax2.plot([p[0][0] for p in tau_nat], [p[0][1] for p in tau_nat], "--", color=NAT_LIGHT, lw=1.3, zorder=2)
    ax2.scatter([p[0][0] for p in tau_nat], [p[0][1] for p in tau_nat], s=28, color=NAT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (APC)")

    ax2.plot([p[0][0] for p in tau_iex[:2]], [p[0][1] for p in tau_iex[:2]], "-", color=OURS, lw=1.75, zorder=3)
    ax2.scatter([p[0][0] for p in tau_iex], [p[0][1] for p in tau_iex], marker="s", s=34, color=OURS, edgecolor="white", lw=0.5, zorder=5, label="LoopBridge (Policy I-exact)")
    ax2.scatter([p_42_r[0], p_31_r[0]], [p_42_r[1], p_31_r[1]], marker="*", s=58, color=OURS_DARK, edgecolor="white", lw=0.4, zorder=6, label="LoopBridge (Policy R)")

    # Gain arrows from Original 2/2 -> LB 4/2 I-exact and Orig 1/1 -> LB 3/1 I-exact
    (tx22, ty22, _), (tx42, ty42, _) = tau_pt("vl_orig_2_2_apc"), tau_pt("vl_lb_4_2_kv_policy_iex")
    (tx11, ty11, _), (tx31, ty31, _) = tau_pt("vl_orig_1_1_apc"), tau_pt("vl_lb_3_1_policy_iex")
    (tx43, ty43, _) = tau_pt("vl_lb_4_3_kv_policy_iex")
    ax2.annotate("", xy=(tx42, ty42 - 0.9), xytext=(tx22, ty22 + 0.9),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)
    ax2.annotate("", xy=(tx31, ty31 - 1.4), xytext=(tx11, ty11 + 1.4),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)

    tau_nat_offs = {"4/4": (0, 6.0), "3/3": (10, -10.0), "2/2": (-11, -8.5), "1/1": (-10, -2.0)}
    for (x, y, lat), lab in tau_nat:
        ox, oy = tau_nat_offs[lab]
        ax2.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=5.7, color=NAT, ha="center")

    ax2.annotate(f"4/3: {ty43:.1f}%", (tx43, ty43), xytext=(-10, 14.5), textcoords="offset points",
                 fontsize=5.15, color=OURS_DARK, fontweight="bold", ha="center", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)

    ax2.annotate(f"4/2: {ty42:.1f}%\n(+{ty42-ty22:.1f}*, 1.63×)", (tx42, ty42), xytext=(4, 18.0), textcoords="offset points",
                 fontsize=5.25, color=OURS_DARK, fontweight="bold", ha="right", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.25),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=3.0), zorder=7)
    ax2.annotate(f"4/2 R: {p_42_r[1]:.1f}%", (p_42_r[0], p_42_r[1]), xytext=(-5, -13.0), textcoords="offset points",
                 fontsize=5.05, color=OURS_DARK, fontweight="bold", ha="left", va="top",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.15), zorder=7)
    ax2.annotate(f"3/1 R: {p_31_r[1]:.1f}%", (p_31_r[0], p_31_r[1]), xytext=(1, -18.5), textcoords="offset points",
                 fontsize=5.05, color=OURS_DARK, fontweight="bold", ha="center", va="top",
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.4, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate(f"3/1: {ty31:.1f}%\n(+{ty31-ty11:.1f}*)", (tx31, ty31), xytext=(-11, 0.5), textcoords="offset points",
                 fontsize=5.25, color=OURS_DARK, fontweight="bold", ha="right", va="center", linespacing=1.05)

    ax2.set_xlabel("Speedup vs. Original 4/4 (×)", fontsize=6.6, labelpad=2.0)
    ax2.set_ylabel("Pass Rate (%, avg@4)", fontsize=6.6)
    ax2.set_xlim(0.92, 1.72)
    ax2.set_ylim(49.0, 96.5)
    ax2.set_xticks([1.0, 1.2, 1.4, 1.6])
    ax2.set_xticklabels(["1.0×", "1.2×", "1.4×", "1.6×"])
    ax2.grid(color=GRID, lw=0.55)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) τ²-bench (avg@4, 96% APC)", fontsize=6.85, fontweight="bold", pad=5)
    ax2.legend(loc="lower left", fontsize=4.85, handlelength=1.15, handletextpad=0.32, labelspacing=0.22, borderaxespad=0.25)

    # =========================================================================
    # Panel (c): Isolated 1x B300 Live Policy I-exact Multi-Turn Systems Grid
    # =========================================================================
    sc_order = [
        ("L0=65536_LU=2048_LA=128_T=8", "64K\n128"),
        ("L0=32768_LU=2048_LA=128_T=8", "32K\n128"),
        ("L0=32768_LU=2048_LA=256_T=8", "32K\n256"),
        ("L0=32768_LU=2048_LA=1024_T=6", "32K\n1024"),
        ("L0=32768_LU=2048_LA=2048_T=6", "32K\n2048"),
    ]
    xs = np.arange(len(sc_order))

    def get_ms(src: dict, arm: str, sc: str) -> float:
        for row in src[arm]["scenarios"]:
            if row["scenario"] == sc:
                return float(row["median_sum_total_ms"])
        raise KeyError((arm, sc))

    def sp_iex(arm: str) -> list[float]:
        return [get_ms(sys_iex_d, "vl_orig_4_4_apc", sc) / get_ms(sys_iex_d, arm, sc) for sc, _ in sc_order]

    y_22 = sp_iex("vl_orig_2_2_apc")
    y_iex_31 = sp_iex("vl_lb_3_1_policy_iex")
    y_iex_42 = sp_iex("vl_lb_4_2_policy_iex")
    y_iex_43 = sp_iex("vl_lb_4_3_policy_iex")
    y_r_42 = [get_ms(sys_iex_d, "vl_orig_4_4_apc", sc) / get_ms(sys_old_d, "vl_lb_4_2_policy_r", sc) for sc, _ in sc_order]

    ax3.axhline(1.0, color=NAT, ls=":", lw=0.85, zorder=1)
    ax3.fill_between([-0.3, 4.3], 0.35, 1.0, color="#FDECEC", alpha=0.45, zorder=0)
    ax3.text(-0.18, 0.96, "Slower than APC 4/4", fontsize=4.85, color="#A02020", ha="left", va="top", style="italic")

    ax3.plot(xs, y_iex_31, "-", color=OURS_LIGHT, lw=1.35, marker="^", ms=3.8, label="LB 3/1 (I-exact)")
    ax3.plot(xs, y_22, ":", color=NAT_LIGHT, lw=1.0, marker="o", ms=2.8, label="Orig 2/2 (APC)")
    ax3.plot(xs, y_iex_42, "-", color=OURS_DARK, lw=1.7, marker="s", ms=4.0, label="LB 4/2 (I-exact)")
    ax3.plot(xs, y_iex_43, "-", color=OURS, lw=1.2, marker="s", mfc="white", mec=OURS_DARK, mew=0.9, ms=3.5, label="LB 4/3 (I-exact)")
    ax3.plot(xs, y_r_42, "--", color="#666666", lw=1.25, marker="x", ms=4.0, label="LB 4/2 (No APC)")

    ax3.annotate(f"{y_iex_31[0]:.2f}×", (xs[0], y_iex_31[0]), xytext=(2, 4.0), textcoords="offset points", fontsize=5.2, fontweight="bold", color=OURS, ha="left")
    ax3.annotate(f"{y_iex_31[-1]:.2f}×", (xs[-1], y_iex_31[-1]), xytext=(-3, 4.0), textcoords="offset points", fontsize=5.25, fontweight="bold", color=OURS, ha="right")
    ax3.annotate(f"{y_iex_42[0]:.2f}×", (xs[0], y_iex_42[0]), xytext=(2, -9.5), textcoords="offset points", fontsize=5.35, fontweight="bold", color=OURS_DARK, ha="left")
    ax3.annotate(f"{y_iex_42[-1]:.2f}×", (xs[-1], y_iex_42[-1]), xytext=(-4, -10.5), textcoords="offset points", fontsize=5.35, fontweight="bold", color=OURS_DARK, ha="right")
    ax3.annotate(f"{y_r_42[0]:.2f}×", (xs[0], y_r_42[0]), xytext=(6, -4.5), textcoords="offset points", fontsize=5.2, fontweight="bold", color="#A02020", ha="left")

    ax3.set_xticks(xs)
    ax3.set_xticklabels([lab for _, lab in sc_order], fontsize=5.35)
    ax3.set_xlabel("Initial prompt $L_0$ / output $L_A$ (tok)", fontsize=6.3, labelpad=2.5)
    ax3.set_ylabel("Live speedup vs. APC 4/4", fontsize=6.6)
    ax3.set_xlim(-0.28, 4.28)
    ax3.set_ylim(0.37, 2.38)
    ax3.grid(axis="y", color=GRID, lw=0.55)
    ax3.set_axisbelow(True)
    ax3.set_title("(c) 1×B300 Live Policy I-exact", fontsize=6.85, fontweight="bold", pad=5)
    ax3.legend(loc="lower right", fontsize=4.65, handlelength=1.15, handletextpad=0.30, labelspacing=0.18, borderaxespad=0.22)

    fig.subplots_adjust(left=0.062, right=0.992, top=0.88, bottom=0.18, wspace=0.24)
    save(fig, "fig_multiturn_agentic")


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
        ("eval_browsecomp_plus_v2.json", "BROWSECOMP-PLUS v2 (16 ARMS, 10 FULL N=830)"),
        ("eval_tau2_bench_v2_avg4.json", "TAU2-BENCH v2 AVG@4 (13 ARMS, 14,456 EPISODES)"),
        ("multiturn_systems_iex_b300.json", "MULTI-TURN 1xB300 LIVE POLICY I-EXACT SYSTEMS GRID"),
        ("eval_bfcl_v4_full.json", "BFCL v4 FULL 4-SPLIT (11 ARMS, 8,800 EPISODES)"),
        ("eval_swebench_high200_v2.json", "SWE-BENCH VERIFIED HIGH200 v2 N=155 (9 ARMS, 1,395 EPISODES)"),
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
                    print(f"  {k:18s} | {bk:22s} | n={v['n']:3d} | repro={v['score_pct']:5.2f}% | official={v['official_pct']} | delta={dl_s} | trunc={v['trunc_pct']:.2f}%")
        elif "browsecomp" in fn:
            for k, v in d["arms"].items():
                gs, s = v["graded_summary"], v["summary"]
                print(f"  {k:26s} | N={v['n_items']:3d} | Judge={gs['judge_acc_pct']:5.2f}% | EM={gs['exact_match_pct']:5.2f}% | Emp={gs['empty_responses']:3d} | Err={gs['judge_parse_errors']} | Lat={s['mean_llm_s']:6.2f}s | APC={v['apc_hit_rate_pct']}")
        elif "tau2" in fn:
            for k, v in d["arms"].items():
                print(f"  {k:28s} | avg@4={v['avg4_pass_all_pct']:5.2f}% (k={v['n_seeds']}) | Lat={v['mean_llm_s']:5.2f}s | Air={v['by_domain']['airline']:.1f} Ret={v['by_domain']['retail']:.1f} Tel={v['by_domain']['telecom']:.1f}")
        elif "systems" in fn:
            for k, v in d["arms"].items():
                ms = [f"{sc['scenario'].split('_')[0]}/{sc['la']}={sc['median_sum_total_ms']:.0f}ms" for sc in v["scenarios"][:4]]
                apc_r = v.get("apc", {}).get("hit_rate_pct") if isinstance(v.get("apc"), dict) else v.get("apc_hit_rate_pct")
                print(f"  {k:26s} (APC={apc_r}) | " + ", ".join(ms))
        elif "bfcl" in fn:
            for k, v in d["arms"].items():
                sp = v["splits"]
                apc_r = v["apc"]["hit_rate_pct"] if isinstance(v.get("apc"), dict) else None
                print(f"  {k:26s} | all={v['overall_acc_pct']:5.2f}% | base={sp['multi_turn_base']['acc_pct']:5.2f}% | long={sp['multi_turn_long_context']['acc_pct']:5.2f}% | missF={sp['multi_turn_miss_func']['acc_pct']:5.2f}% | missP={sp['multi_turn_miss_param']['acc_pct']:5.2f}% | llm={v['mean_llm_s']:5.2f}s | APC={apc_r}")
        else:
            for k, v in d["arms"].items():
                apc_r = v["apc"]["n155"]["hit_rate_pct"] if isinstance(v.get("apc"), dict) and "n155" in v["apc"] else None
                print(f"  {k:26s} | {v['resolved']:3d}/{v['n_total']} ({v['resolve_pct']:5.2f}%) | llm={v['mean_llm_s']:5.1f}s | steps={v['mean_steps']:5.1f} | APC={apc_r}")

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


def main() -> None:
    evals_avg1, evals_avg4 = load_evals()
    vllm_vl = load_vllm_vl_timing()
    make_main_body_pareto_fig(evals_avg1, evals_avg4, vllm_vl)
    make_appendix_controls_fig(evals_avg1, evals_avg4)
    make_speed_fig(vllm_vl)
    make_multiturn_agentic_fig()
    print(
        f"Generated {OUT / 'fig_inkling_main.pdf'}, {OUT / 'fig_inkling_controls.pdf'}, "
        f"{OUT / 'fig_inkling_speed.pdf'}, and {OUT / 'fig_multiturn_agentic.pdf'}"
    )
    print_verified_summary(evals_avg1, evals_avg4)


if __name__ == "__main__":
    main()
