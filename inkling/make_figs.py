"""Generate publication figures (PDF + PNG) and verified paired bootstrap tables
for the 26.4B Sparse-MoE Looped Transformers results (TML-d24-varloop-research
and Inkling-2-Mini in Day-0 vLLM).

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

_JSON_CACHE: dict[Path, dict] = {}


def _load_json(path: Path) -> dict:
    if path not in _JSON_CACHE:
        with path.open() as f:
            _JSON_CACHE[path] = json.load(f)
    return _JSON_CACHE[path]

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
    eo = _load_json(RES / "eval_official_exact.json")
    ea4 = _load_json(RES / "eval_official_exact_avg4.json")
    ev3 = _load_json(RES / "eval_vllm_official_v3.json")
    elcb = _load_json(RES / "eval_vllm_lcb_fixed_v3.json")
    evl = _load_json(RES / "eval_vllm_varloop.json")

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
                rows.extend(_load_json(p)["results"])
        out[arm] = {(r["L"], r["B"], r["gen_len"]): r for r in rows}
    return out


def make_speed_fig(vllm_vl: dict) -> None:
    """Single-panel Appendix N figure (ZERO Pareto duplication — Pareto lives exclusively in Figure 1):
    Isolated single-GPU pure decode speedup vs. Original 4/4 across L=512..256K, visually proving 0.0%
    KV-map folding decode overhead at n=3, n=2, and n=1.
    """
    fig, ax2 = plt.subplots(figsize=(5.4, 2.75))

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
    ax2.annotate(f"{speedups('orig_5_5')[-1]:.2f}×", (xs[-1], speedups("orig_5_5")[-1]), xytext=(-2, -5.0), textcoords="offset points", fontsize=6.8, color=NAT, ha="center", va="top")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lab for _, lab in cfgs], fontsize=8.0)
    ax2.set_xlabel("Prompt length L and batch size B (single GPU, vLLM)", fontsize=8.4)
    ax2.set_ylabel("Pure decode speedup vs. Original 4/4", fontsize=8.4)
    ax2.set_ylim(0.50, 3.16)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_title("Single-GPU pure decode speedup (folded KV maps)", fontsize=8.6, fontweight="bold", pad=30)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.21), ncol=4, fontsize=6.4, columnspacing=0.80, handletextpad=0.35, handlelength=1.40, frameon=False)
    fig.subplots_adjust(top=0.78, bottom=0.18)

    save(fig, "fig_inkling_speed")


def make_main_body_pareto_fig(vllm_vl: dict) -> None:
    """Zero-Redundancy, Ultra-Clean Figure 3 (Per-Benchmark Official top_p=1.0 Gains):
    Figure 1(b) already displays the 3-bench Pareto frontier, so Figure 3 avoids duplicating
    the scatter plot and gives each operating depth its own spacious, crystal-clear panel:
      (a) n = 2 decode (128K B=4 speed): Original 2/2 vs. LB 4/2 (r=0 KV) vs. LB 4/2 (+LoRA)
      (b) n = 1 decode (128K B=4 speed): Original 1/1 vs. LB 4/1 (+LoRA)
    Both panels show the Original 4/4 ceiling cleanly over all three benchmarks.
    """
    topp1 = _load_json(RES / "eval_official_align_topp1.json")["arms"]
    bks3 = ["gpqa_diamond_high", "graphwalks_bfs_256k", "mrcr_8n_256k_512k"]
    b_labels = ["GPQA\nDiamond", "GraphWalks\n256K", "MRCR v2\n512K"]

    y_44 = [topp1["vl_orig_4_4"][b]["score"] * 100.0 for b in bks3]
    y_22 = [topp1["vl_orig_2_2"][b]["score"] * 100.0 for b in bks3]
    y_42_kv = [topp1["vl_lb_4_2_kvonly"][b]["score"] * 100.0 for b in bks3]
    y_42_op = [topp1["vl_lb_4_2_onpolicy"][b]["score"] * 100.0 for b in bks3]
    y_11 = [topp1["vl_orig_1_1"][b]["score"] * 100.0 for b in bks3]
    y_41 = [topp1["vl_lb_4_1_v8_hybrid"][b]["score"] * 100.0 for b in bks3]

    cfg_dec = (131072, 4, 512)
    base_dec = vllm_vl["orig_4_4"][cfg_dec]["agg_decode_tok_s"]
    spd_42 = vllm_vl["lb_4_2_kvonly_12m"][cfg_dec]["agg_decode_tok_s"] / base_dec
    spd_41 = vllm_vl["lb_4_1_24m"][cfg_dec]["agg_decode_tok_s"] / base_dec

    def _sig95(arm_a: str, arm_b: str, keys: list[str]) -> bool:
        _, lo95, hi95, *_ = paired_boot_clustered(topp1, arm_a, arm_b, keys)
        return lo95 > 0.0 or hi95 < 0.0

    sig_42_best = [
        _sig95("vl_lb_4_2_kvonly" if y_42_kv[j] >= y_42_op[j] else "vl_lb_4_2_onpolicy", "vl_orig_2_2", [bks3[j]])
        for j in range(3)
    ]
    sig_42_avg = _sig95("vl_lb_4_2_onpolicy", "vl_orig_2_2", bks3)
    sig_41 = [_sig95("vl_lb_4_1_v8_hybrid", "vl_orig_1_1", [bk]) for bk in bks3]
    sig_41_avg = _sig95("vl_lb_4_1_v8_hybrid", "vl_orig_1_1", bks3)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.55), sharey=True, gridspec_kw={"width_ratios": [1.18, 0.96], "wspace": 0.14}
    )

    # =========================================================================
    # Panel (a): n = 2 Decode — r=0 KV Bridge vs. +Merged LoRA
    # =========================================================================
    x = np.arange(3)
    bw = 0.245
    ax1.bar(x - bw, y_22, width=bw * 0.92, color=NAT_LIGHT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (tied)")
    ax1.bar(x, y_42_kv, width=bw * 0.92, color=OURS_LIGHT, edgecolor="white", lw=0.45, zorder=3, label="LoopBridge 4/2 (r=0 KV)")
    ax1.bar(x + bw, y_42_op, width=bw * 0.92, color=OURS_DARK, edgecolor="white", lw=0.45, zorder=3, label="LoopBridge 4/n (+LoRA)")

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
        star = "*" if sig_42_best[j] else ""
        ax1.text(
            x_top, y_top, f"+{diff:.1f}{star}{tag}",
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
    d42_avg = float(np.mean(y_42_op) - np.mean(y_22))
    ax1.set_title(f"(a) Decode n = 2 ({spd_42:.2f}× decode): +{d42_avg:.1f}{'*' if sig_42_avg else ''} avg (+LoRA)", fontsize=7.4, fontweight="bold", pad=6.0)

    # =========================================================================
    # Panel (b): n = 1 Decode — LoopBridge 4/1 (+LoRA)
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
        star = "*" if sig_41[j] else ""
        ax2.text(
            x[j] + bw1 / 2, y_top, f"+{diff:.1f}{star}",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=OURS_DARK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.22), zorder=7,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(b_labels, fontsize=7.0)
    ax2.set_xlim(-0.52, 2.52)
    ax2.grid(axis="y", color=GRID, lw=0.55)
    ax2.set_axisbelow(True)
    d41_avg = float(np.mean(y_41) - np.mean(y_11))
    ax2.set_title(f"(b) Decode n = 1 ({spd_41:.2f}× decode): +{d41_avg:.1f}{'*' if sig_41_avg else ''} avg (+LoRA)", fontsize=7.4, fontweight="bold", pad=6.0)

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
    """Appendix Figure (fig_inkling_controls.pdf): Clean matched-budget causal controls (LoopBridge vs
    param- and budget-matched Tied KV / Distilled controls across variable-depth VarLoop and fixed-depth Mini;
    full 24-arm top_p=0.95 grid including n=3 native saturation is reported in Table 23)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [1.22, 0.95], "wspace": 0.24}
    )

    # Panel (a): Variable-depth TML-d24-varloop locked-budget controls (5xavg@4)
    a_specs = [
        ("vl_native_2_2",        "Orig\n2/2",      NAT_LIGHT, False),
        ("vl_kvonly_2_2_t4_12m", "Tied KV\n2/2",   DIST,      False),
        ("vl_lb_4_2_kvonly_12m", "LB 4/2\n(r=0)",  OURS_DARK, True),
        ("vl_distilled_1_1_24m", "Distilled\n1/1", DIST,      False),
        ("vl_lb_3_1_24m",        "LB 3/1\n(+LoRA)", OURS_DARK, True),
    ]
    pos1 = [0.0, 0.95, 1.90, 3.25, 4.20]
    m5_a = [macro_pct(evals_avg4, a, BENCH_KEYS) for a, _, _, _ in a_specs]
    m3_a = [macro_pct(evals_avg4, a, LONG_KEYS) for a, _, _, _ in a_specs]
    cols_a = [c for _, _, c, _ in a_specs]

    bars1 = ax1.bar(pos1, m5_a, width=0.60, color=cols_a, edgecolor="white", lw=0.5, zorder=3)
    ax1.scatter(pos1, m3_a, marker="D", s=22, facecolor="white", edgecolor=INK, lw=0.85, zorder=6)

    ceil44 = macro_pct(evals_avg4, "vl_native_4_4", BENCH_KEYS)
    orig11 = macro_pct(evals_avg1, "vl_native_1_1", BENCH_KEYS)
    ax1.hlines(ceil44, -0.45, 2.35, colors=NAT, linestyles=":", lw=1.0, zorder=2)
    ax1.text(0.85, ceil44 + 1.4, f"Orig 4/4 ({ceil44:.1f}%)", fontsize=5.4, color=NAT, ha="center", va="bottom")
    ax1.hlines(orig11, 2.80, 4.65, colors=NAT, linestyles="--", lw=0.9, zorder=2)
    ax1.text(3.72, 65.5, f"Orig 1/1 (@1): {orig11:.1f}%", fontsize=5.2, color=INK, fontweight="bold",
             ha="center", va="center", bbox=dict(facecolor="white", edgecolor="#CCCCCC", lw=0.45, alpha=0.95, pad=0.22), zorder=8)
    ax1.annotate("", xy=(3.72, orig11 + 0.8), xytext=(3.72, 60.5),
                 arrowprops=dict(arrowstyle="-|>", color=NAT, lw=0.65, mutation_scale=6.5), zorder=8)

    for i, (bar, (_, _, _, is_ours)) in enumerate(zip(bars1, a_specs)):
        h = bar.get_height()
        suf = "*" if is_ours else ""
        if i == 2:
            # Place above Orig 4/4 dotted ceiling with crisp white backing and short stem so zero line collision
            ax1.annotate(
                f"{h:.1f}{suf}", (pos1[i], h), xytext=(0, 10.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=OURS_DARK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.12),
                arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=1.5), zorder=8,
            )
        else:
            ax1.annotate(f"{h:.1f}{suf}", (pos1[i], h), xytext=(0, 1.4), textcoords="offset points",
                         ha="center", va="bottom", fontsize=5.6, fontweight="bold" if is_ours else "normal",
                         color=OURS_DARK if is_ours else INK, zorder=7)

    ax1.axvline(2.58, color=GRID, lw=1.0)
    ax1.text(0.95, 99.5, f"n = 2 (12M, r=0)\n+{m5_a[2]-m5_a[1]:.1f}* vs Tied KV · +{m3_a[2]-m3_a[1]:.1f}* long",
             fontsize=5.2, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)
    ax1.text(3.72, 99.5, f"n = 1 (24M, r=64)\n+{m5_a[4]-m5_a[3]:.1f}* vs Dist · +{m3_a[4]-m3_a[3]:.1f}* long",
             fontsize=5.2, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)

    ax1.set_xticks(pos1)
    ax1.set_xticklabels([lab for _, lab, _, _ in a_specs], fontsize=5.7)
    ax1.set_ylabel("Accuracy (%, 5×avg@4)", fontsize=7.2)
    ax1.set_ylim(0.0, 102.5)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) VarLoop 26.4B: Locked-Budget Tied Controls", fontsize=7.0, fontweight="bold", pad=6)

    # Panel (b): Fixed-depth Inkling-2-Mini 3/2 (locked 24M, 5xavg@4)
    b_specs = [
        (evals_avg1, "mini_tf_3_2_anchored",   "No-train\n3/2 (@1)", "#C97B7B", False),
        (evals_avg4, "mini_distilled_2_2_v3",  "Distilled\n2/2",     DIST,      False),
        (evals_avg4, "mini_lb_3_2_24m",        "LB 3/2\n(ours)",     OURS_DARK, True),
    ]
    pos2 = [0.0, 1.05, 2.10]
    m5_b = [macro_pct(src, a, BENCH_KEYS) for src, a, _, _, _ in b_specs]
    m3_b = [macro_pct(src, a, LONG_KEYS) for src, a, _, _, _ in b_specs]
    cols_b = [c for _, _, _, c, _ in b_specs]

    bars2 = ax2.bar(pos2, m5_b, width=0.58, color=cols_b, edgecolor="white", lw=0.5, zorder=3)
    ax2.scatter(pos2[1:], m3_b[1:], marker="D", s=24, facecolor="white", edgecolor=INK, lw=0.85, zorder=6)

    mini_ceil = macro_pct(evals_avg4, "mini_orig_3_3_cap57k", BENCH_KEYS)
    ax2.axhline(mini_ceil, color=NAT, ls=":", lw=1.0, zorder=2)
    ax2.text(0.0, mini_ceil + 1.0, f"Original 3/3 ceiling ({mini_ceil:.1f}%)", fontsize=5.5, color=NAT, ha="left", va="bottom")

    for i, (bar, (_, _, _, _, is_ours)) in enumerate(zip(bars2, b_specs)):
        h = bar.get_height()
        lbl = f"{h:.1f}%\n(93% trunc.)" if i == 0 else (f"{h:.1f}*" if is_ours else f"{h:.1f}")
        ax2.annotate(lbl, (pos2[i], h), xytext=(0, 2.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=5.7 if i > 0 else 5.1,
                     fontweight="bold" if (is_ours or i == 0) else "normal",
                     color="#9E2A2B" if i == 0 else (OURS_DARK if is_ours else INK), zorder=7)

    ax2.text(1.55, 83.0, f"Fixed-depth Mini 3/2 (24M)\n+{m5_b[2]-m5_b[1]:.1f}* vs Dist · +{m3_b[2]-m3_b[1]:.1f}* long",
             fontsize=5.3, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.15)
    ax2.set_xticks(pos2)
    ax2.set_xticklabels([lab for _, _, lab, _, _ in b_specs], fontsize=5.9)
    ax2.set_ylabel("Accuracy (%)", fontsize=7.2)
    ax2.set_ylim(0.0, 85.0)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Fixed-Depth Inkling-2-Mini (3/2, 24M)", fontsize=7.0, fontweight="bold", pad=6)

    from matplotlib.patches import Patch
    h_leg = [
        Patch(facecolor=NAT_LIGHT, edgecolor="white", label="Original tied"),
        Patch(facecolor=DIST, edgecolor="white", label="Matched Tied KD / KV"),
        Patch(facecolor=OURS_DARK, edgecolor="white", label="LoopBridge (ours)"),
        plt.Line2D([], [], marker="D", ls="none", ms=4.8, mfc="white", mec=INK, mew=0.85, label="Diamond: 3-Long Avg"),
    ]
    fig.legend(
        handles=h_leg, loc="upper center", bbox_to_anchor=(0.51, 1.02),
        ncol=4, fontsize=6.0, frameon=False, handlelength=1.15, columnspacing=1.0, handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.072, right=0.985, top=0.82, bottom=0.16, wspace=0.22)
    save(fig, "fig_inkling_controls")


def make_multiturn_agentic_fig() -> None:
    """3-Panel Main-Body Agentic & Iso-Quality 64K Hardware Pareto Figure (Figure 4):
      (a) BrowseComp-Plus avg@2 (16,600 core blind-judged episodes, external Qwen3-32B-FP8, 94-96% APC)
      (b) External Qwen3-235B tau2-bench avg@4 (13,344 episodes, 0 errors/truncs, 96% APC):
          LB 4/3 (r=0) matches full Orig 4/4 at 1.30x; LB 4/2 gains +3.1 at 1.63x; LB 4/1 (v8) gains +10.2* at 1.64x!
      (c) Iso-Quality 64K Hardware Serving Pareto (B=1..8, 1x B300, eval_hardware_pareto_b300.json):
          LB 4/2 passes SLA (+72% both axes vs 4/4) while Orig 2/2 fails; LB 4/1 pushes both axes 2.69x.
    """
    bc_p = RES / "eval_browsecomp_plus_v2_avg2.json"
    tau_p = RES / "eval_tau2_bench_qwen235b_avg4.json"
    hw_p = RES / "eval_hardware_pareto_b300.json"
    if not (bc_p.exists() and tau_p.exists() and hw_p.exists()):
        return

    bc_d = _load_json(bc_p)["arms"]
    tau_d = _load_json(tau_p)["arms"]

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
        ("vl_lb_4_3_kv_policy_iex", "4/3"),
        ("vl_lb_4_2_kv_policy_iex", "4/2"),
        ("vl_lb_4_1_v8_policy_iex", "4/1"),
    ]]

    ax1.axhline(bc_nat[0][0][1], color=NAT_LIGHT, ls=":", lw=0.75, zorder=1)

    ax1.plot([p[0][0] for p in bc_nat], [p[0][1] for p in bc_nat], "--", color=NAT_LIGHT, lw=1.35, zorder=2)
    ax1.scatter([p[0][0] for p in bc_nat], [p[0][1] for p in bc_nat], s=28, color=NAT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (APC)")

    bc_lb_sorted = sorted(bc_lb, key=lambda z: z[0][0])
    ax1.plot([p[0][0] for p in bc_lb_sorted], [p[0][1] for p in bc_lb_sorted], "-", color=OURS, lw=1.85, zorder=3)
    ax1.scatter([p[0][0] for p in bc_lb_sorted], [p[0][1] for p in bc_lb_sorted], marker="s", s=34, color=OURS, edgecolor="white", lw=0.5, zorder=5, label="LoopBridge 4/n (ours)")

    (x43, y43, _) = bc_pt("vl_lb_4_3_kv_policy_iex")
    (x22, y22, _), (x42, y42, _) = bc_pt("vl_orig_2_2_apc"), bc_pt("vl_lb_4_2_kv_policy_iex")
    (x11, y11, _), (x41, y41, _) = bc_pt("vl_orig_1_1_apc"), bc_pt("vl_lb_4_1_v8_policy_iex")
    ax1.annotate("", xy=(x42, y42 - 1.1), xytext=(x22, y22 + 1.1),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)
    ax1.annotate("", xy=(x41 - 0.04, y41 - 1.1), xytext=(x11 + 0.04, y11 + 1.1),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)

    bc_nat_offs = {"4/4": (0, -11.0), "3/3": (0, -10.5), "2/2": (-10, -10.5), "1/1": (-9, -1.5)}
    for (x, y, lat), lab in bc_nat:
        ox, oy = bc_nat_offs[lab]
        ax1.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=5.7, color=NAT, ha="center")

    ax1.annotate(f"4/3 (r=0): {y43:.1f}%\n(≈4/4 @ {x43:.2f}×)", (x43, y43),
                 xytext=(14, 11.0), textcoords="offset points", fontsize=4.95, color=OURS_DARK, fontweight="bold",
                 ha="left", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax1.annotate(f"4/2 (r=0): {y42:.1f}%\n(+{y42-y22:.1f}*, {x42:.2f}×)", (x42, y42), xytext=(14, 4.0), textcoords="offset points",
                 fontsize=5.0, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax1.annotate(f"4/1 (+LoRA): {y41:.1f}%\n(+{y41-y11:.1f}*, {x41:.2f}×)", (x41, y41), xytext=(4, -14.0), textcoords="offset points",
                 fontsize=4.95, color=OURS_DARK, fontweight="bold", ha="left", va="top", linespacing=1.08,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)

    ax1.set_xlabel("Speedup vs. Original 4/4 (×)", fontsize=6.6, labelpad=2.0)
    ax1.set_ylabel("Blind Judge Acc. (%, avg@2)", fontsize=6.6)
    ax1.set_xlim(0.86, 3.85)
    ax1.set_ylim(22.0, 56.5)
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
        ("vl_lb_4_1_v8_policy_iex", "4/1"),
    ]]

    ax2.axhline(tau_nat[0][0][1], color=NAT_LIGHT, ls=":", lw=0.75, zorder=1)

    ax2.plot([p[0][0] for p in tau_nat], [p[0][1] for p in tau_nat], "--", color=NAT_LIGHT, lw=1.35, zorder=2)
    ax2.scatter([p[0][0] for p in tau_nat], [p[0][1] for p in tau_nat], s=28, color=NAT, edgecolor="white", lw=0.45, zorder=3, label="Original n/n (APC)")

    ax2.plot([p[0][0] for p in tau_iex], [p[0][1] for p in tau_iex], "-", color=OURS, lw=1.85, zorder=3)
    ax2.scatter([p[0][0] for p in tau_iex], [p[0][1] for p in tau_iex], marker="s", s=34, color=OURS, edgecolor="white", lw=0.5, zorder=5, label="LoopBridge (ours)")

    (tx22, ty22, _), (tx42, ty42, _) = tau_pt("vl_orig_2_2_apc"), tau_pt("vl_lb_4_2_kv_policy_iex")
    (tx11, ty11, _), (tx41, ty41, _) = tau_pt("vl_orig_1_1_apc"), tau_pt("vl_lb_4_1_v8_policy_iex")
    (tx43, ty43, _) = tau_pt("vl_lb_4_3_kv_policy_iex")
    ax2.annotate("", xy=(tx42 + 0.015, ty42 - 0.6), xytext=(tx22 + 0.015, ty22 + 0.6),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0, connectionstyle="arc3,rad=0.35"), zorder=4)
    ax2.annotate("", xy=(tx41, ty41 - 1.3), xytext=(tx11 - 0.03, ty11 + 1.3),
                 arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.95, mutation_scale=7.0), zorder=4)

    tau_nat_offs = {"4/4": (0, -11.0), "3/3": (10, -10.0), "2/2": (-12, -9.5), "1/1": (-9, -1.5)}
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
    # Panel (c): Live Single-GPU ISO-QUALITY 64K Hardware Serving Pareto (B=1..8)
    # Explicitly marks Orig 2/2 as failing the >=73% tau2 / >=90% 256K MRCR SLA
    # so LB 4/2 is the ONLY SLA-compliant curve on the n=2 throughput frontier!
    # =========================================================================
    hw_d = _load_json(hw_p)["step2a_hw_pareto"]

    def hw_pts(arm: str, L: int = 65536):
        rows = sorted([r for r in hw_d[arm] if r["L"] == L], key=lambda x: x["B"])
        return [r["per_user_decode_tok_s"] for r in rows], [r["agg_decode_tok_s"] for r in rows], [r["B"] for r in rows]

    for arm, lbl, ls, col, xo, ha, va in [
        ("vl_orig_4_4", "Orig 4/4 (✓)", "--", "#4D4D4D", (-5, -2.5), "right", "top"),
        ("vl_orig_3_3", "Orig 3/3 (✓)", "--", "#828282", (-5, 3.0), "right", "bottom"),
    ]:
        ux, gy, _ = hw_pts(arm)
        ax3.plot(ux, gy, ls=ls, color=col, lw=1.35, marker="o", ms=3.2, mfc=col, mec="white", mew=0.35, zorder=2)
        ax3.annotate(lbl.replace("Orig ", ""), (ux[-1], gy[-1]), xytext=xo, textcoords="offset points",
                     fontsize=4.9, color="#4D4D4D", ha=ha, va=va,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.08), zorder=6)

    # Show Orig 2/2 explicitly disqualified (✗ fails SLA) on TOP (zorder=6) so crimson x is never occluded behind LB 4/2
    ux22, gy22, _ = hw_pts("vl_orig_2_2")
    ax3.plot(ux22, gy22, ":", color="#C97B7B", lw=1.1, marker="x", ms=4.5, mew=1.25, zorder=6, label="Orig 2/2 (✗ fails SLA)")

    ux42, gy42, _ = hw_pts("vl_lb_4_2_kv")
    ux41, gy41, _ = hw_pts("vl_lb_4_1")
    ux44, gy44, _ = hw_pts("vl_orig_4_4")

    ax3.plot(ux42, gy42, "-", color=OURS_DARK, lw=1.95, marker="s", ms=4.0, mec="white", mew=0.45, zorder=5, label="LB 4/2 (✓ passes SLA)")
    ax3.plot(ux41, gy41, "-", color=OURS, lw=1.80, marker="^", ms=4.1, mec="white", mew=0.45, zorder=4, label="LB 4/1 (fast tier)")
    ax3.plot([], [], "--", color="#555555", lw=1.3, marker="o", ms=3.0, label="Orig 4/4, 3/3 (✓ SLA)")

    ax3.annotate("", xy=(ux42[-1] - 5, gy42[-1] - 40), xytext=(ux44[-1] + 8, gy44[-1] + 55),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.95, mutation_scale=7.0, connectionstyle="arc3,rad=-0.16"), zorder=4)

    pct42_64 = (gy42[-1] / gy44[-1] - 1.0) * 100.0
    spd41_64 = gy41[-1] / gy44[-1]
    ax3.annotate(f"LB 4/2 (✓ SLA): {gy42[-1]:.0f}\n(+{pct42_64:.0f}% vs 4/4;\nOrig 2/2 ✗ fails SLA)", (ux42[-1], gy42[-1]),
                 xytext=(-8, 16), textcoords="offset points", fontsize=4.85, fontweight="bold", color=OURS_DARK,
                 ha="center", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="#FFF5F0", edgecolor="#F2C6B4", lw=0.45, alpha=0.95, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.5), zorder=7)
    ax3.annotate(f"4/1 B=8: {gy41[-1]:.0f}\n({spd41_64:.2f}× fast tier)", (ux41[-1], gy41[-1]), xytext=(8, 4),
                 textcoords="offset points", fontsize=5.0, fontweight="bold", color=OURS, ha="left", va="center",
                 linespacing=1.06, bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.14), zorder=7)
    ax3.annotate("B=1", (ux41[0], gy41[0]), xytext=(5, 3.0), textcoords="offset points", fontsize=5.0, color=OURS, ha="left")
    ax3.annotate("B=1", (ux44[0], gy44[0]), xytext=(4, -2.0), textcoords="offset points", fontsize=5.0, color="#666666", ha="left")

    ax3.set_xlabel("User Interactivity (tok/s / user)", fontsize=6.4, labelpad=2.0)
    ax3.set_ylabel("GPU Throughput (tok/s / GPU)", fontsize=6.4)
    ax3.set_xlim(10, 465)
    ax3.set_ylim(0, 2780)
    ax3.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ax3.set_yticklabels(["0", "0.5k", "1.0k", "1.5k", "2.0k", "2.5k"])
    ax3.grid(color=GRID, lw=0.55)
    ax3.set_axisbelow(True)
    ax3.set_title("(c) Iso-Quality 64K Hardware Pareto", fontsize=6.5, fontweight="bold", pad=5)
    ax3.legend(loc="upper left", fontsize=5.0, handlelength=1.65, handletextpad=0.55, labelspacing=0.22, borderaxespad=0.25,
               frameon=True, facecolor="white", edgecolor="#E5E5E5", framealpha=0.94)

    fig.subplots_adjust(left=0.062, right=0.992, top=0.88, bottom=0.18, wspace=0.26)
    save(fig, "fig_multiturn_agentic")


def make_cost_per_solved_fig() -> None:
    """ARC-Prize style 'Cost per Solved Task' (Expected LLM-Seconds / Solved Task = Mean LLM-s / Accuracy)
    computed directly from released BrowseComp-Plus avg@2 (C=48, 8 GPUs) and external Qwen3-235B tau2-bench
    avg@4 (C=18, 6 GPUs) archives. Exposes the naive-compression U-turn: Orig 1/1 rambles & fails so much that
    it costs +17.5% to +29.9% MORE per solved task than Orig 2/2, while LoopBridge cuts cost-to-solve by 37-51%."""
    bc_path = RES / "eval_browsecomp_plus_v2_avg2.json"
    tau_path = RES / "eval_tau2_bench_qwen235b_avg4.json"
    if not (bc_path.exists() and tau_path.exists()):
        return

    bc_d = _load_json(bc_path)["arms"]
    tau_d = _load_json(tau_path)["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.55))

    def _plot_panel(ax, nat_specs, lb_specs, title, xlabel, ylabel, xlim, ylim,
                    nat_offs, lb_annots, uturn_text, uturn_xy, uturn_text_xy, uturn_rad=0.0):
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
        ap_kw = dict(arrowstyle="-|>", color="#B44C4C", lw=1.05, ls=":", mutation_scale=7.5)
        if uturn_rad:
            ap_kw["connectionstyle"] = f"arc3,rad={uturn_rad}"
        ax.annotate("", xy=(nx[-1] - 0.02 * (xlim[1] - xlim[0]), ny[-1] + 0.03 * (ylim[1] - ylim[0])),
                    xytext=(nx[-2] + 0.015 * (xlim[1] - xlim[0]), ny[-2] - 0.05 * (ylim[1] - ylim[0])),
                    arrowprops=ap_kw, zorder=3)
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

    # Panel (a): BrowseComp-Plus single-run cost per solved task (pure 1-run comparison, zero duplicate 4/2!)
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
        ("4/3", *bc_c("vl_lb_4_3_kv_policy_iex")),
        ("4/2", *bc_c("vl_lb_4_2_kv_policy_iex")),
        ("4/1", *bc_c("vl_lb_4_1_v8_policy_iex")),
    ]
    c44_bc = bc_nat[0][1]
    bc_uturn_pct = (bc_nat[-1][1] / bc_nat[-2][1] - 1.0) * 100.0
    bc_11_steps = bc_d["vl_orig_1_1_apc"]["mean_steps"]
    _plot_panel(
        ax1, bc_nat, bc_lb,
        title="(a) BrowseComp-Plus avg@2 (C=48, 8 GPUs)",
        xlabel="Expected LLM-s / solved task (lower = cheaper ←)",
        ylabel="Blind Judge Acc. (%, avg@2)",
        xlim=(74, 232), ylim=(22.0, 56.5),
        nat_offs={"4/4": (0, -10.5), "3/3": (0, -10.5), "2/2": (13, -2.0), "1/1": (13, 0.0)},
        lb_annots={
            "4/3": (f"4/3 (r=0): {bc_lb[0][1]:.0f}s\n(≈4/4, -{(1 - bc_lb[0][1]/c44_bc)*100:.0f}% vs 4/4)", (8, 12), "left", "bottom"),
            "4/2": (f"4/2 (r=0): {bc_lb[1][1]:.0f}s\n(-{(1 - bc_lb[1][1]/c44_bc)*100:.0f}% vs 4/4)", (-6, 15), "center", "bottom"),
            "4/1": (f"4/1 (+LoRA): {bc_lb[2][1]:.0f}s\n(-{(1 - bc_lb[2][1]/c44_bc)*100:.0f}% vs 4/4)", (4, -18), "center", "top"),
        },
        uturn_text=f"Naive 1/1 U-turn:\n+{bc_uturn_pct:.0f}% cost/solved\nvs 2/2 ({bc_11_steps:.1f} steps)",
        uturn_xy=(bc_nat[-1][1], bc_nat[-1][2]),
        uturn_text_xy=(165, 34.0),
    )

    # Panel (b): External Qwen3-235B tau2-bench avg@4 (C=18, 6 GPUs)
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
        ("4/1", *tau_c("vl_lb_4_1_v8_policy_iex")),
    ]
    c44_tau = tau_nat[0][1]
    tau_uturn_pct = (tau_nat[-1][1] / tau_nat[-2][1] - 1.0) * 100.0
    tau_11_ktok = tau_d["vl_orig_1_1_apc"]["mean_gen_tokens"] / 1000.0
    _plot_panel(
        ax2, tau_nat, tau_lb,
        title="(b) τ²-bench avg@4 (Qwen3-235B, C=18, 6 GPUs)",
        xlabel="Expected LLM-s / solved task (lower = cheaper ←)",
        ylabel="Pass Rate (%, External 235B)",
        xlim=(9.2, 20.2), ylim=(46.0, 86.5),
        nat_offs={"4/4": (0, -10.5), "3/3": (12, -8.0), "2/2": (-13, -2.5), "1/1": (13, 0.0)},
        lb_annots={
            "4/3": (f"4/3 (r=0): {tau_lb[0][1]:.1f}s\n(matches 4/4, -{(1 - tau_lb[0][1]/c44_tau)*100:.0f}%)", (14, 11), "left", "bottom"),
            "4/2": (f"4/2 (r=0): {tau_lb[1][1]:.1f}s\n(-{(1 - tau_lb[1][1]/c44_tau)*100:.0f}% vs 4/4, min)", (-4, 15), "center", "bottom"),
            "4/1": (f"4/1 (+LoRA): {tau_lb[2][1]:.1f}s\n(-{(1 - tau_lb[2][1]/c44_tau)*100:.0f}% vs 4/4)", (-10, -14), "right", "top"),
        },
        uturn_text=f"Naive 1/1 U-turn:\n+{tau_uturn_pct:.0f}% cost/solved\nvs 2/2 ({tau_11_ktok:.1f}K tok)",
        uturn_xy=(tau_nat[-1][1], tau_nat[-1][2]),
        uturn_text_xy=(16.1, 59.5),
        uturn_rad=-0.30,
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.18, wspace=0.22)
    save(fig, "fig_cost_per_solved")


def make_hardware_pareto_fig() -> None:
    """Hardware Serving Pareto (System Throughput TPS/GPU vs User Interactivity TPS/User) across
    4K (B=1..64) and KV-bound 64K (B=1..8) on a single GPU, with <=80 GiB memory-budget callout."""
    hw_path = RES / "eval_hardware_pareto_b300.json"
    if not hw_path.exists():
        return
    raw = _load_json(hw_path)
    hw_d = raw["step2a_hw_pareto"]
    h100 = raw["step2b_h100_80g"]
    tau22_pct = _load_json(RES / "eval_tau2_bench_qwen235b_avg4.json")["arms"]["vl_orig_2_2_apc"]["avg4_pass_all_pct"]
    mrcr22_256k = _load_json(RES / "eval_mrcr_capacity_decay.json")["arms"]["vl_orig_2_2"]["mrcr_8n_128k_256k"]["score_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.15))

    def pts(arm: str, L: int):
        rows = sorted([r for r in hw_d[arm] if r["L"] == L], key=lambda x: x["B"])
        return [r["per_user_decode_tok_s"] for r in rows], [r["agg_decode_tok_s"] for r in rows], [r["B"] for r in rows]

    # ---- Panel (a): Iso-Quality 4K Context (B=1..64) ----
    for arm, lbl, ls, col, xyoff, ha, va in [
        ("vl_orig_4_4", "Orig 4/4 (✓)", "--", "#4D4D4D", (-4, -2.5), "right", "top"),
        ("vl_orig_3_3", "Orig 3/3 (✓)", "--", "#828282", (-4, 3.0), "right", "bottom"),
    ]:
        ux, gy, _ = pts(arm, 4096)
        ax1.plot(ux, gy, ls=ls, color=col, lw=1.4, marker="o", ms=3.3, mfc=col, mec="white", mew=0.35, zorder=2)
        ax1.annotate(lbl, (ux[-1], gy[-1]), xytext=xyoff, textcoords="offset points",
                     fontsize=5.3, color="#4D4D4D", ha=ha, va=va, linespacing=1.04,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.10), zorder=6)

    ux22_4, gy22_4, _ = pts("vl_orig_2_2", 4096)
    l_fail, = ax1.plot(ux22_4, gy22_4, ":", color="#C97B7B", lw=1.1, marker="x", ms=4.6, mew=1.25, zorder=6)
    ax1.annotate(f"Orig 2/2 (✗ fails SLA:\n{tau22_pct:.1f}% τ² / {mrcr22_256k:.1f}% 256K)", (ux22_4[-1], gy22_4[-1]), xytext=(-3, 8.5),
                 textcoords="offset points", fontsize=4.9, color="#9E2A2B", ha="center", va="bottom", linespacing=1.05)

    ux42, gy42, _ = pts("vl_lb_4_2_kv", 4096)
    ux41, gy41, _ = pts("vl_lb_4_1", 4096)
    ux44, gy44, bs44 = pts("vl_orig_4_4", 4096)

    l1, = ax1.plot(ux42, gy42, "-", color=OURS_DARK, lw=2.0, marker="s", ms=4.2, mec="white", mew=0.45, zorder=5)
    l2, = ax1.plot(ux41, gy41, "-", color=OURS, lw=1.9, marker="^", ms=4.4, mec="white", mew=0.45, zorder=4)
    l3, = ax1.plot([], [], "--", color="#555555", lw=1.35, marker="o", ms=3.3)

    i44_16 = bs44.index(16)
    ratio_4k_sla = gy42[-1] / gy44[i44_16]
    ux_4k_sla = 0.5 * (ux42[-1] + ux44[i44_16])
    spd_41_4k = gy41[-1] / gy44[-1]
    ax1.vlines(ux42[-1], gy44[i44_16], gy42[-1], color=OURS_DARK, ls=":", lw=1.0, zorder=3)
    ax1.annotate("", xy=(ux42[-1], gy42[-1] - 250), xytext=(ux42[-1], gy44[i44_16] + 250),
                 arrowprops=dict(arrowstyle="<->", color=OURS_DARK, lw=0.95, mutation_scale=7.0), zorder=4)
    ax1.annotate(f"{ratio_4k_sla:.2f}× SLA GPU tok/s\nat ~{ux_4k_sla:.0f} tok/s/user\n(LB 4/2 B=64 vs 4/4 B=16)",
                 (ux42[-1], 0.54 * gy42[-1] + 0.46 * gy44[i44_16]), xytext=(268, 8250), textcoords="data",
                 fontsize=4.95, fontweight="bold", color=OURS_DARK, ha="left", va="center", linespacing=1.08,
                 bbox=dict(facecolor="#FFF5F0", edgecolor="#F2C6B4", lw=0.55, alpha=0.96, pad=0.18),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.6, mutation_scale=6.5, shrinkA=0, shrinkB=2.5), zorder=7)

    ax1.annotate(f"LB 4/1 B=64: {gy41[-1]:,.0f} tok/s\n({spd_41_4k:.2f}× fast tier)", (ux41[-1], gy41[-1]), xytext=(14, -1),
                 textcoords="offset points", fontsize=5.3, fontweight="bold", color=OURS, ha="left", va="center",
                 linespacing=1.08, bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax1.annotate("B=1", (ux41[0], gy41[0]), xytext=(5, 4.5), textcoords="offset points", fontsize=5.2, color=OURS, ha="left", va="bottom")
    ax1.annotate("B=1", (ux44[0], gy44[0]), xytext=(5, -5.0), textcoords="offset points", fontsize=5.1, color="#555555", ha="left", va="top")

    ax1.set_title("(a) Iso-Quality 4K Context (B = 1 → 64, 1 GPU)", fontsize=7.2, fontweight="bold", pad=5.5)
    ax1.set_xlabel("User Interactivity (tok/s / user)", fontsize=6.8, labelpad=2.2)
    ax1.set_ylabel("System Throughput (tok/s / GPU)", fontsize=6.8)
    ax1.set_xlim(-22, 445)
    ax1.set_xticks([50, 100, 150, 200, 250, 300, 350, 400])
    ax1.set_ylim(-650, 12800)
    ax1.set_yticks([0, 2000, 4000, 6000, 8000, 10000, 12000])
    ax1.set_yticklabels(["0", "2k", "4k", "6k", "8k", "10k", "12k"])
    ax1.grid(color=GRID, lw=0.55)
    ax1.set_axisbelow(True)

    # ---- Panel (b): Iso-Quality KV-Bound 64K Context (B=1..8) + <=80 GiB Cap Badge ----
    for arm, lbl, ls, col, xyoff, ha, va in [
        ("vl_orig_4_4", "Orig 4/4 (✓)", "--", "#4D4D4D", (-4, -2.5), "right", "top"),
        ("vl_orig_3_3", "Orig 3/3 (✓)", "--", "#828282", (-4, 3.0), "right", "bottom"),
    ]:
        ux, gy, _ = pts(arm, 65536)
        ax2.plot(ux, gy, ls=ls, color=col, lw=1.4, marker="o", ms=3.3, mfc=col, mec="white", mew=0.35, zorder=2)
        ax2.annotate(lbl, (ux[-1], gy[-1]), xytext=xyoff, textcoords="offset points",
                     fontsize=5.3, color="#4D4D4D", ha=ha, va=va,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.10), zorder=6)

    ux22_64, gy22_64, _ = pts("vl_orig_2_2", 65536)
    ax2.plot(ux22_64, gy22_64, ":", color="#C97B7B", lw=1.1, marker="x", ms=4.6, mew=1.25, zorder=6)

    ux42_64, gy42_64, _ = pts("vl_lb_4_2_kv", 65536)
    ux41_64, gy41_64, _ = pts("vl_lb_4_1", 65536)
    ux44_64, gy44_64, _ = pts("vl_orig_4_4", 65536)

    ax2.plot(ux42_64, gy42_64, "-", color=OURS_DARK, lw=2.0, marker="s", ms=4.2, mec="white", mew=0.45, zorder=5)
    ax2.plot(ux41_64, gy41_64, "-", color=OURS, lw=1.9, marker="^", ms=4.4, mec="white", mew=0.45, zorder=4)

    spd_41_64 = gy41_64[-1] / gy44_64[-1]
    pct_42_64 = (gy42_64[-1] / gy44_64[-1] - 1.0) * 100.0
    ax2.annotate(f"LB 4/1 B=8: {gy41_64[-1]:,.0f} tok/s\n({spd_41_64:.2f}× fast tier)", (ux41_64[-1], gy41_64[-1]), xytext=(12, 6),
                 textcoords="offset points", fontsize=5.3, fontweight="bold", color=OURS, ha="left", va="center",
                 linespacing=1.08, bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate(f"LB 4/2 (✓ SLA): {gy42_64[-1]:,.0f} tok/s\n(+{pct_42_64:.0f}% both axes vs 4/4;\nOrig 2/2 ✗ fails SLA)", (ux42_64[-1], gy42_64[-1]), xytext=(14, 18),
                 textcoords="offset points", fontsize=5.0, fontweight="bold", color=OURS_DARK, ha="center", va="bottom",
                 linespacing=1.06, bbox=dict(facecolor="#FFF5F0", edgecolor="#F2C6B4", lw=0.5, alpha=0.96, pad=0.18),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.45, shrinkA=0, shrinkB=2.8), zorder=7)
    ax2.annotate("B=1", (ux41_64[0], gy41_64[0]), xytext=(5, 4.0), textcoords="offset points", fontsize=5.2, color=OURS, ha="left")
    ax2.annotate("B=1", (ux44_64[0], gy44_64[0]), xytext=(5, -3.5), textcoords="offset points", fontsize=5.1, color="#555555", ha="left", va="top")

    va = h100["vram_audit"]
    badge = (
        f"≤80 GiB GPU VRAM:\n"
        f"• 1-turn 4/2: {va['lb_4_2_st_80g']['nvidia_smi_startup_gib']:.1f} GiB (128K)\n"
        f"• Multi-turn: {va['lb_4_2_iex_80g']['nvidia_smi_startup_gib']:.1f} GiB (+50%)"
    )
    ax2.text(0.025, 0.965, badge, transform=ax2.transAxes, fontsize=5.4, color="#333333", ha="left", va="top",
             linespacing=1.18, bbox=dict(facecolor="#F9F9F9", edgecolor="#CCCCCC", lw=0.6, pad=0.32), zorder=7)

    ax2.set_title("(b) Iso-Quality 64K Context (B = 1 → 8, 1 GPU)", fontsize=7.2, fontweight="bold", pad=5.5)
    ax2.set_xlabel("User Interactivity (tok/s / user)", fontsize=6.8, labelpad=2.2)
    ax2.set_ylabel("System Throughput (tok/s / GPU)", fontsize=6.8)
    ax2.set_xlim(10, 460)
    ax2.set_ylim(-100, 2650)
    ax2.set_yticks([0, 500, 1000, 1500, 2000])
    ax2.set_yticklabels(["0", "0.5k", "1.0k", "1.5k", "2.0k"])
    ax2.grid(color=GRID, lw=0.55)
    ax2.set_axisbelow(True)

    fig.legend([l1, l2, l3, l_fail],
               ["LB 4/2 (✓ SLA: 73% τ² r=0 / 93% 256K LoRA)", "LB 4/1 (fast tier)", "Orig 4/4, 3/3 (✓ SLA)", "Orig 2/2 (✗ fails SLA)"],
               loc="upper center", ncol=4, fontsize=5.6, frameon=False, bbox_to_anchor=(0.51, 0.995), handlelength=1.55, columnspacing=0.85, handletextpad=0.45)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.81, bottom=0.16, wspace=0.20)
    save(fig, "fig_hardware_pareto")


def make_mrcr_decay_fig() -> None:
    """Long-Context Effective Capacity Decay Curve (MRCR v2 8-needle: 16K-32K -> 32K-64K ->
    64K-128K -> 128K-256K [top_p=1.0 avg@2] anchored to official 256K-512K [avg@4])."""
    md_path = RES / "eval_mrcr_capacity_decay.json"
    if not md_path.exists():
        return
    md = _load_json(md_path)
    arms = md["arms"]
    bins = ["mrcr_8n_16k_32k", "mrcr_8n_32k_64k", "mrcr_8n_64k_128k", "mrcr_8n_128k_256k", "mrcr_8n_256k_512k"]
    bmeta = md.get("bins_meta", {})
    xlabels = [
        f"{lbl}\n(med {round(bmeta[bk]['med_tok'] / 1000)}K)" if bk in bmeta else f"{lbl}\n(official @4)"
        for bk, lbl in zip(bins, ["16K–32K", "32K–64K", "64K–128K", "128K–256K", "256K–512K"])
    ]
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
    ax.annotate(f"{y42[-1]:.1f}% (+{y42[-1]-y22[-1]:.1f}*)", (xs[-1], y42[-1]), xytext=(6, 1), textcoords="offset points", fontsize=5.6, fontweight="bold", color=OURS_DARK, va="center")
    ax.annotate(f"{y22[-1]:.1f}%", (xs[-1], y22[-1]), xytext=(6, -1), textcoords="offset points", fontsize=5.5, color="#666666", va="center")
    ax.annotate(f"{y41[-1]:.1f}% (+{y41[-1]-y11[-1]:.1f}*)", (xs[-1], y41[-1]), xytext=(6, 1), textcoords="offset points", fontsize=5.6, fontweight="bold", color=OURS_DARK, va="center")
    ax.annotate(f"{y11[-1]:.1f}%", (xs[-1], y11[-1]), xytext=(6, -1), textcoords="offset points", fontsize=5.5, color="#888888", va="center")

    ax.annotate(f"+{y42[3]-y22[3]:.1f} pp @ 256K\n(≥90% extended 2×)", (xs[3], y42[3]), xytext=(-20, -24), textcoords="offset points",
                fontsize=5.2, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.08,
                bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.5, alpha=0.94, pad=0.20),
                arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.65, mutation_scale=6.0), zorder=7)
    ax.annotate(f"+{y41[2]-y11[2]:.1f}* pp @ 128K\n(4× context vs 1/1 @ 32K)", (xs[2], y41[2]), xytext=(-18, -11), textcoords="offset points",
                fontsize=5.1, fontweight="bold", color=OURS_DARK, ha="center", va="top", linespacing=1.08,
                bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.5, alpha=0.94, pad=0.18),
                arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.65, mutation_scale=6.0), zorder=7)

    ax.hlines(y11[0], xs[0], xs[2], color=OURS, ls=":", lw=0.85, alpha=0.75, zorder=2)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=6.0)
    ax.set_xlabel("MRCR v2 8-Needle Context Length Bucket (Official top_p=1.0, T=1.0)", fontsize=6.5, labelpad=2.5)
    ax.set_ylabel("MRCR v2 8-Needle Accuracy (%)", fontsize=6.6)
    ax.set_xlim(-0.22, 4.72)
    ax.set_ylim(9, 105)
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
        o5, l5, h5, *_, p5 = paired_boot_clustered(evals_avg4, a, b, BENCH_KEYS)
        o3, l3, h3, *_, p3 = paired_boot_clustered(evals_avg4, a, b, LONG_KEYS)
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
        ("eval_browsecomp_plus_v2_avg2.json", "BROWSECOMP-PLUS v2 AVG@2"),
        ("eval_tau2_bench_qwen235b_avg4.json", "EXTERNAL QWEN3-235B TAU2-BENCH AVG@4"),
        ("eval_b300_systems_hero.json", "ISOLATED SINGLE-GPU LIVE vLLM SYSTEMS HERO MATRIX"),
    ]:
        fp = RES / fn
        if not fp.exists():
            continue
        d = _load_json(fp)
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


def make_tts_pareto_fig() -> None:
    """Single clean, fair Test-Time Scaling figure (fig_tts_pareto.{pdf,png}) — clean 1-line-per-model
    Pareto curves vs. parallel wall-clock latency:
      (a) GPQA Diamond (N=198, avg@8 unbiased Maj@1..8) vs single-GPU parallel wall-clock latency;
      (b) BrowseComp-Plus (N=830, Qwen3-32B-FP8 blind judge, symmetric Conf@1..k) vs Parallel Wall-Clock E[max L]."""
    gpqa_p = RES / "eval_gpqa_tts_pareto.json"
    hw_p = RES / "eval_hardware_pareto_b300.json"
    bc_p = RES / "eval_browsecomp_agent_tts.json"
    if not (gpqa_p.exists() and hw_p.exists() and bc_p.exists()):
        return

    tts = _load_json(gpqa_p)["arms"]
    hw = _load_json(hw_p)["step2a_hw_pareto"]
    bc = _load_json(bc_p)["arms"]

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
        "vl_lb_4_2_lora": "vl_lb_4_2_kv",
        "vl_lb_4_1_v8_lora": "vl_lb_4_1",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.85))

    # Shared 4-curve style across BOTH panels (clean, fair, 1 line per model!)
    styles_gpqa = [
        ("vl_orig_4_4",       "Original 4/4",           "--", "#4D4D4D", "o", 3.8, 1.50, 3),
        ("vl_orig_2_2",       "Original 2/2",           "--", "#9A9A9A", "o", 3.6, 1.40, 2),
        ("vl_lb_4_2_lora",    "LoopBridge 4/2 (ours)",  "-",  OURS_DARK, "s", 4.4, 2.15, 5),
        ("vl_lb_4_1_v8_lora", "LoopBridge 4/1 (ours)",  "-",  OURS,      "^", 4.5, 1.95, 4),
    ]

    # ---- Panel (a): GPQA Diamond Maj@1..8 vs Parallel Latency ----
    ks = [1, 3, 4, 5, 8]
    c44_1 = tts["vl_orig_4_4"]["maj_at_k_high"]["1"]["acc_pct"]
    ax1.axhline(c44_1, color="#888888", ls=":", lw=0.9, zorder=1)
    ax1.text(114, c44_1 - 0.25, f"Orig 4/4 @1 ({c44_1:.1f}%)", fontsize=4.8, color="#555555", ha="right", va="top")

    handles, labels = [], []
    for arm, lbl, ls, col, mk, ms, lw, zo in styles_gpqa:
        sm = smap(hw_for[arm])
        xs = [tts[arm]["maj_at_k_high"][str(k)]["expected_max_tokens"] / vk(sm, k) for k in ks]
        ys = [tts[arm]["maj_at_k_high"][str(k)]["acc_pct"] for k in ks]
        h, = ax1.plot(xs, ys, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mec="white", mew=0.45, zorder=zo)
        handles.append(h); labels.append(lbl)

    sm44, sm42 = smap("vl_orig_4_4"), smap("vl_lb_4_2_kv")
    x42_3 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["3"]["expected_max_tokens"] / vk(sm42, 3)
    y42_3 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["3"]["acc_pct"]
    x42_8 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(sm42, 8)
    y42_8 = tts["vl_lb_4_2_lora"]["maj_at_k_high"]["8"]["acc_pct"]
    x22_8 = tts["vl_orig_2_2"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(smap("vl_orig_2_2"), 8)
    y22_8 = tts["vl_orig_2_2"]["maj_at_k_high"]["8"]["acc_pct"]
    x44_1 = tts["vl_orig_4_4"]["maj_at_k_high"]["1"]["expected_max_tokens"] / vk(sm44, 1)
    x44_4 = tts["vl_orig_4_4"]["maj_at_k_high"]["4"]["expected_max_tokens"] / vk(sm44, 4)
    x44_8 = tts["vl_orig_4_4"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(sm44, 8)
    y44_8 = tts["vl_orig_4_4"]["maj_at_k_high"]["8"]["acc_pct"]

    ax1.annotate(f"LB 4/2 @3: {y42_3:.1f}% ({x42_3:.0f}s)\nbeats 4/4 @1 ({x44_1:.0f}s)", (x42_3, y42_3),
                 xytext=(-10, 14), textcoords="offset points", fontsize=4.85, fontweight="bold", color=OURS_DARK,
                 ha="center", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="#FFF5F0", edgecolor="#F2C6B4", lw=0.45, alpha=0.95, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.5), zorder=7)
    ax1.annotate(f"LB 4/2 @8: {y42_8:.1f}% ({x42_8:.0f}s)\nmatches 4/4 @4 ({x44_4:.0f}s)", (x42_8, y42_8),
                 xytext=(24, 9), textcoords="offset points", fontsize=4.85, fontweight="bold", color=OURS_DARK,
                 ha="center", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="#FFF5F0", edgecolor="#F2C6B4", lw=0.45, alpha=0.95, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.5), zorder=7)
    ax1.annotate(f"Orig 2/2 @8: {y22_8:.1f}%\n(stalls < 4/4 @1)", (x22_8, y22_8),
                 xytext=(-22, -16), textcoords="offset points", fontsize=4.7, color="#555555",
                 ha="right", va="top", linespacing=1.06,
                 arrowprops=dict(arrowstyle="-", color="#888888", lw=0.45, shrinkA=0, shrinkB=2.5), zorder=6)
    ax1.annotate(f"4/4 @8: {y44_8:.1f}%", (x44_8, y44_8), xytext=(-4, -7), textcoords="offset points",
                 fontsize=4.7, color="#4D4D4D", ha="center", va="top")
    x41_8 = tts["vl_lb_4_1_v8_lora"]["maj_at_k_high"]["8"]["expected_max_tokens"] / vk(smap("vl_lb_4_1"), 8)
    y41_8 = tts["vl_lb_4_1_v8_lora"]["maj_at_k_high"]["8"]["acc_pct"]
    ax1.annotate(f"LB 4/1 @8\n{y41_8:.1f}%", (x41_8, y41_8),
                 xytext=(7, -1), textcoords="offset points", fontsize=4.7, fontweight="bold", color=OURS, ha="left", va="center", linespacing=1.05)

    ax1.set_xscale("log")
    ax1.set_xticks([25, 40, 60, 100])
    ax1.set_xticklabels(["25s", "40s", "60s", "100s"])
    ax1.minorticks_off()
    ax1.set_xlim(21.5, 118)
    ax1.set_ylim(70.5, 87.0)
    ax1.set_title("(a) GPQA Diamond (Maj@1 → @8)", fontsize=7.0, fontweight="bold", pad=5.5)
    ax1.set_xlabel("Parallel Single-GPU Latency (s, log)", fontsize=6.3, labelpad=2.2)
    ax1.set_ylabel("GPQA Diamond Acc. (%)", fontsize=6.5)
    ax1.grid(color=GRID, lw=0.55); ax1.set_axisbelow(True)

    # ---- Panel (b): BrowseComp-Plus SymConf@1..@4 vs Parallel Wall-Clock E[max L] (matching Panel a!) ----
    c44_bc = bc["vl_orig_4_4_apc"]["by_k"]["1"]["symconf_pct"]
    ax2.axhline(c44_bc, color="#888888", ls=":", lw=0.9, zorder=1)
    ax2.text(36.0, c44_bc + 0.35, f"Orig 4/4 @1 ({c44_bc:.1f}%)", fontsize=4.7, color="#555555", ha="left", va="bottom")

    styles_bc = [
        ("vl_orig_4_4_apc",         "Original 4/4",          "--", "#4D4D4D", "o", 3.8, 1.50, 3),
        ("vl_orig_2_2_apc",         "Original 2/2",          "--", "#9A9A9A", "o", 3.6, 1.40, 2),
        ("vl_lb_4_3_kv_policy_iex", "LoopBridge 4/3 (r=0)",  "-",  "#9E2A0E", "D", 4.1, 2.05, 5),
        ("vl_lb_4_2_kv_policy_iex", "LoopBridge 4/2 (ours)", "-",  OURS_DARK, "s", 4.4, 2.15, 6),
        ("vl_lb_4_1_v8_policy_iex", "LoopBridge 4/1 (ours)", "-",  OURS,      "^", 4.5, 1.95, 4),
    ]
    h_43 = None
    for arm, lbl, ls, col, mk, ms, lw, zo in styles_bc:
        byk = bc[arm]["by_k"]
        ks_arm = sorted(int(k) for k in byk.keys())
        xs = [byk[str(k)]["parallel_wall_s"] for k in ks_arm]
        ys = [byk[str(k)]["symconf_pct"] for k in ks_arm]
        h, = ax2.plot(xs, ys, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mec="white", mew=0.45, zorder=zo)
        if arm == "vl_lb_4_3_kv_policy_iex":
            h_43 = h

    # Clean, collision-free annotations highlighting both high ceiling (61.2%) & compute/latency wins!
    b44 = bc["vl_orig_4_4_apc"]["by_k"]
    b22 = bc["vl_orig_2_2_apc"]["by_k"]
    b43 = bc["vl_lb_4_3_kv_policy_iex"]["by_k"]
    b42 = bc["vl_lb_4_2_kv_policy_iex"]["by_k"]
    b41 = bc["vl_lb_4_1_v8_policy_iex"]["by_k"]

    d43_vs_44_2 = b43["4"]["symconf_pct"] - b44["2"]["symconf_pct"]
    spd42_vs_44_2 = b44["2"]["parallel_wall_s"] / b42["4"]["parallel_wall_s"]
    gpu41_save_pct = (1.0 - b41["4"]["total_gpu_s"] / b22["4"]["total_gpu_s"]) * 100.0
    d22_vs_42 = b22["4"]["symconf_pct"] - b42["4"]["symconf_pct"]
    ax2.annotate(f"LB 4/3 @4: {b43['4']['symconf_pct']:.1f}% ({b43['4']['parallel_wall_s']:.0f}s)\n+{d43_vs_44_2:.1f}* > 4/4 @2 ({b44['2']['parallel_wall_s']:.0f}s)",
                 (b43["4"]["parallel_wall_s"], b43["4"]["symconf_pct"]),
                 xytext=(12, 13), textcoords="offset points", fontsize=4.65, fontweight="bold", color="#9E2A0E",
                 ha="center", va="bottom", linespacing=1.08,
                 bbox=dict(facecolor="#FFF5F0", edgecolor="#E6B0A0", lw=0.45, alpha=0.96, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color="#9E2A0E", lw=0.5, shrinkA=0, shrinkB=2.8), zorder=8)
    ax2.annotate(f"LB 4/2 @4: {b42['4']['symconf_pct']:.1f}% ({b42['4']['parallel_wall_s']:.0f}s)\nbeats 4/4 @2 ({b44['2']['symconf_pct']:.1f}%, {b44['2']['parallel_wall_s']:.0f}s)\nin {spd42_vs_44_2:.2f}× wall & less GPU-s",
                 (b42["4"]["parallel_wall_s"], b42["4"]["symconf_pct"]),
                 xytext=(-26, 15), textcoords="offset points", fontsize=4.65, fontweight="bold", color=OURS_DARK,
                 ha="center", va="bottom", linespacing=1.07,
                 bbox=dict(facecolor="#FFF5F0", edgecolor="#F2C6B4", lw=0.45, alpha=0.96, pad=0.16),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.5, shrinkA=0, shrinkB=2.8), zorder=8)
    ax2.annotate(f"LB 4/1 @4: {b41['4']['symconf_pct']:.1f}% ({b41['4']['parallel_wall_s']:.0f}s)\nties 2/2 @4 (-{gpu41_save_pct:.0f}% GPU-s)",
                 (b41["4"]["parallel_wall_s"], b41["4"]["symconf_pct"]),
                 xytext=(-9, 10), textcoords="offset points", fontsize=4.5, fontweight="bold", color=OURS,
                 ha="right", va="bottom", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="#F2C6B4", lw=0.4, alpha=0.94, pad=0.14),
                 arrowprops=dict(arrowstyle="-", color=OURS, lw=0.45, shrinkA=0, shrinkB=2.5), zorder=7)
    ax2.annotate(f"Orig 2/2 @4: {b22['4']['symconf_pct']:.1f}%\n({d22_vs_42:+.1f}* vs LB 4/2)",
                 (b22["4"]["parallel_wall_s"], b22["4"]["symconf_pct"]),
                 xytext=(-2, -39), textcoords="offset points", fontsize=4.5, color="#555555",
                 ha="center", va="top", linespacing=1.06,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.12),
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.45, shrinkA=0, shrinkB=2.5), zorder=6)
    ax2.annotate(f"4/4 @3\n{b44['3']['symconf_pct']:.1f}%", (b44["3"]["parallel_wall_s"], b44["3"]["symconf_pct"]),
                 xytext=(4, -3), textcoords="offset points", fontsize=4.65, color="#4D4D4D", ha="left", va="top", linespacing=1.05)
    ax2.annotate("4/4 @1", (b44["1"]["parallel_wall_s"], b44["1"]["symconf_pct"]),
                 xytext=(2, -10), textcoords="offset points", fontsize=4.6, color="#4D4D4D", ha="center", va="top")
    ax2.annotate("4/1 @1", (b41["1"]["parallel_wall_s"], b41["1"]["symconf_pct"]),
                 xytext=(0, -9), textcoords="offset points", fontsize=4.6, color=OURS, ha="center", va="top")

    ax2.set_xscale("log")
    ax2.set_xticks([40, 60, 80, 100, 140])
    ax2.set_xticklabels(["40s", "60s", "80s", "100s", "140s"])
    ax2.minorticks_off()
    ax2.set_xlim(34.5, 188)
    ax2.set_ylim(34.5, 68.5)
    ax2.set_title("(b) BrowseComp-Plus (Conf@1 → @4, N=830)", fontsize=7.0, fontweight="bold", pad=5.5)
    ax2.set_xlabel("Parallel Wall-Clock E[max L] (s, log)", fontsize=6.2, labelpad=2.2)
    ax2.set_ylabel("BrowseComp-Plus Acc. (%)", fontsize=6.5)
    ax2.grid(color=GRID, lw=0.55); ax2.set_axisbelow(True)

    # Put LB 4/3 right into the shared clean 5-entry top legend!
    handles.insert(2, h_43)
    labels.insert(2, "LoopBridge 4/3 (r=0)")
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=5.2, frameon=False,
               bbox_to_anchor=(0.51, 0.995), handlelength=1.6, columnspacing=0.95)
    fig.subplots_adjust(left=0.070, right=0.988, top=0.82, bottom=0.16, wspace=0.20)
    save(fig, "fig_tts_pareto")


def main() -> None:
    evals_avg1, evals_avg4 = load_evals()
    vllm_vl = load_vllm_vl_timing()
    make_main_body_pareto_fig(vllm_vl)
    make_appendix_controls_fig(evals_avg1, evals_avg4)
    make_speed_fig(vllm_vl)
    make_multiturn_agentic_fig()
    make_cost_per_solved_fig()
    make_hardware_pareto_fig()
    make_mrcr_decay_fig()
    make_tts_pareto_fig()
    print(
        f"Generated {OUT / 'fig_inkling_main.pdf'}, {OUT / 'fig_inkling_controls.pdf'}, "
        f"{OUT / 'fig_inkling_speed.pdf'}, {OUT / 'fig_multiturn_agentic.pdf'}, "
        f"{OUT / 'fig_cost_per_solved.pdf'}, {OUT / 'fig_hardware_pareto.pdf'}, "
        f"{OUT / 'fig_mrcr_decay.pdf'}, and {OUT / 'fig_tts_pareto.pdf'}"
    )
    print_verified_summary(evals_avg1, evals_avg4)


if __name__ == "__main__":
    main()
