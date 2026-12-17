"""Generate publication-grade vector PDF + 300-DPI PNG SWE-bench Verified figures from JSON.

Reads strictly from `inkling/results/eval_swebench_verified.json` (zero hardcoded numbers):
  - paper/figs/fig_swe_pareto_causal.{pdf,png}
  - paper/figs/fig_swe_mechanism_decomp.{pdf,png}

Usage:
  uv run --with numpy --with matplotlib python paper/make_swe_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "inkling" / "results" / "eval_swebench_verified.json"
OUT_DIR = ROOT / "paper" / "figs"

OURS = "#EB6834"
OURS_DARK = "#C94A18"
OURS_LIGHT = "#F5A888"
DIST = "#2A78D6"
NAT = "#4D4D4D"
NAT_LIGHT = "#9A9A9A"
INK = "#1A1A1A"
GRID = "#ECECEC"


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.size": 8.0,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": NAT,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.color": NAT,
        "ytick.color": NAT,
        "axes.labelcolor": INK,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def _save(fig, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        print("wrote", out)
    plt.close(fig)


def make_pareto_causal(d: dict) -> None:
    arms = d["full500"]["arms"]
    bkt = d["exogenous_buckets"]
    ba = bkt["arms"]
    bn = bkt["n_by_bucket"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Full 500 Pareto Frontier & Equal-Budget Causal Control ---
    o44 = arms["orig_4_4"]
    o33 = arms["orig_3_3"]
    o22 = arms["orig_2_2"]
    o11 = arms["orig_1_1"]
    d11 = arms["distilled_1_1_35m"]
    v8 = arms["lb_4_1_v8"]
    v10 = arms["lb_4_1_agent_v10_3seed"]

    # Native symmetric frontier (2/2 -> 3/3) and LoopBridge 2-point frontier (v10 -> 3/3)
    ax0.plot([o22["mean_llm_s"], o33["mean_llm_s"]], [o22["resolved_pct"], o33["resolved_pct"]],
             "--", color=NAT_LIGHT, lw=1.35, zorder=2, label="Native Pareto (2/2–3/3)")
    ax0.plot([v10["mean_llm_s"], o33["mean_llm_s"]], [v10["resolved_pct"], o33["resolved_pct"]],
             "-", color=OURS, lw=2.2, zorder=3, label="Empirical 2-point Pareto")
    ax0.axhline(o33["resolved_pct"], color=NAT, ls=":", lw=0.85, alpha=0.65, zorder=1)

    # Native symmetric points
    nat_pts = [(o44, "Orig 4/4"), (o33, "Orig 3/3"), (o22, "Orig 2/2"), (o11, "Orig 1/1")]
    ax0.scatter([p["mean_llm_s"] for p, _ in nat_pts], [p["resolved_pct"] for p, _ in nat_pts],
                s=34, color=NAT, edgecolor="white", lw=0.65, zorder=4)
    # Distilled 1/1 (35M)
    ax0.scatter([d11["mean_llm_s"]], [d11["resolved_pct"]],
                marker="s", s=44, color=DIST, edgecolor="white", lw=0.7, zorder=5)
    # LB 4/1 v8 (0 SWE)
    ax0.scatter([v8["mean_llm_s"]], [v8["resolved_pct"]],
                marker="o", s=38, color=OURS_LIGHT, edgecolor=OURS_DARK, lw=0.95, zorder=5)
    # LB 4/1 Agent-v10 (3-seed mean + min-max end-capped bars)
    x_lo = v10["mean_llm_s"] - v10["llm_s_minmax"][0]
    x_hi = v10["llm_s_minmax"][1] - v10["mean_llm_s"]
    y_lo = v10["resolved_pct"] - v10["resolved_minmax"][0]
    y_hi = v10["resolved_minmax"][1] - v10["resolved_pct"]
    ax0.errorbar(
        [v10["mean_llm_s"]], [v10["resolved_pct"]],
        xerr=[[x_lo], [x_hi]], yerr=[[y_lo], [y_hi]],
        fmt="*", ms=11.5, color=OURS, markeredgecolor=OURS_DARK, markeredgewidth=0.85,
        ecolor=OURS_DARK, elinewidth=1.0, capsize=2.5, zorder=6,
    )

    # Causal arrows: Orig 1/1 -> Distilled 1/1 (data only) and Distilled 1/1 -> LB 4/1 (bridge)
    ax0.annotate("", xy=(d11["mean_llm_s"] + 3.0, d11["resolved_pct"] - 0.8),
                 xytext=(o11["mean_llm_s"] - 3.0, o11["resolved_pct"] + 0.8),
                 arrowprops=dict(arrowstyle="-|>", color=DIST, ls="--", lw=1.15, mutation_scale=8.5), zorder=4)
    ax0.annotate("", xy=(v10["mean_llm_s"] + 5.2, v10["resolved_pct"] - 0.8),
                 xytext=(d11["mean_llm_s"] - 3.8, d11["resolved_pct"] + 1.0),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=1.65, mutation_scale=9.5), zorder=5)

    # Clean non-overlapping text labels
    ax0.text(92.0, 78.5,
             f"LB 4/1 (3-seed): {v10['resolved_pct']:.1f}±{v10['resolved_sd']:.1f}% ({v10['mean_llm_s']:.0f}s)\n"
             f"{v10['spd_vs_33']:.2f}× vs. 3/3 · {v10['spd_vs_44']:.2f}× vs. 4/4",
             fontsize=6.0, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.14,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8))
    ax0.annotate("", xy=(v10["mean_llm_s"], v10["resolved_pct"] + 1.0),
                 xytext=(116.0, 78.4),
                 arrowprops=dict(arrowstyle="-", color=OURS_DARK, lw=0.6))

    ax0.text(v8["mean_llm_s"] - 6.0, v8["resolved_pct"] - 1.9,
             f"LB 4/1 Stage-1\n({v8['resolved_pct']:.1f}%, 0 SWE)",
             fontsize=5.7, color=OURS_DARK, ha="right", va="top", linespacing=1.08)
    ax0.text(o33["mean_llm_s"] + 2.0, o33["resolved_pct"] + 1.4,
             f"Orig 3/3: {o33['resolved_pct']:.1f}% ({o33['mean_llm_s']:.0f}s)",
             fontsize=5.9, color=INK, fontweight="bold", ha="left", va="bottom")
    ax0.text(o44["mean_llm_s"] - 2.0, o44["resolved_pct"] - 1.5,
             f"Orig 4/4\n{o44['resolved_pct']:.1f}%",
             fontsize=5.8, color=NAT, ha="center", va="top", linespacing=1.08)
    ax0.text(o22["mean_llm_s"] + 4.0, o22["resolved_pct"] - 0.3,
             f"Orig 2/2: {o22['resolved_pct']:.1f}%",
             fontsize=5.8, color=NAT, ha="left", va="top")
    ax0.text(d11["mean_llm_s"] + 5.5, d11["resolved_pct"] + 0.3,
             f"Distilled 1/1 (35M tok)\n{d11['resolved_pct']:.1f}% ({d11['mean_llm_s']:.0f}s)",
             fontsize=5.7, color=DIST, fontweight="bold", ha="left", va="center", linespacing=1.08)
    ax0.text(o11["mean_llm_s"] + 5.0, o11["resolved_pct"],
             f"Orig 1/1: {o11['resolved_pct']:.1f}%\n({o11['mean_llm_s']:.0f}s, slower than 2/2!)",
             fontsize=5.6, color=NAT, ha="left", va="center", linespacing=1.08)
    max_p_dist = v10["mcnemar_p_max_vs_dist11"]
    ax0.text(124.5, 61.2,
             f"+{v10['delta_vs_dist11_pp']:.1f} pp* (all p≤{max_p_dist:.2e})\n{v10['spd_vs_dist11']:.2f}× faster",
             fontsize=5.8, color=OURS_DARK, fontweight="bold", ha="center", va="center", linespacing=1.12,
             bbox=dict(facecolor="white", edgecolor=OURS_LIGHT, boxstyle="round,pad=0.28", lw=0.85))

    ax0.set_title("(a) Full 500 Pareto Frontier & Causal Control", fontsize=7.6, fontweight="bold", color=INK, pad=6)
    ax0.set_xlabel("Mean LLM wall latency per task (s, lower is faster)", fontsize=6.9, labelpad=3)
    ax0.set_ylabel("SWE-bench Verified resolved (%)", fontsize=6.9, labelpad=2.5)
    ax0.set_xlim(88, 278)
    ax0.set_ylim(55.5, 84.2)
    ax0.set_xticks([100, 140, 180, 220, 260])
    ax0.set_yticks([60, 65, 70, 75, 80])
    ax0.grid(color=GRID, lw=0.6)
    ax0.set_axisbelow(True)
    ax0.tick_params(labelsize=6.6)

    # --- Panel (b): Exogenous Context-Length Scaling ---
    xs = np.arange(4)
    keys = ["lt32k", "32_64k", "64_128k", "ge128k"]
    xlabels = [
        f"<32K\n(N={bn['lt32k']})",
        f"32–64K\n(N={bn['32_64k']})",
        f"64–128K\n(N={bn['64_128k']})",
        f"≥128K\n(N={bn['ge128k']})",
    ]
    series = [
        ("orig_4_4", "Orig 4/4", NAT, "-", "o", 4.0, 1.2),
        ("orig_3_3", "Orig 3/3", NAT, "--", "^", 4.2, 1.2),
        ("orig_2_2", "Orig 2/2", NAT_LIGHT, ":", "D", 3.6, 1.2),
        ("orig_1_1", "Orig 1/1", NAT_LIGHT, "-.", "v", 3.8, 1.2),
        ("distilled_1_1_35m", "Distilled 1/1 (35M tok)", DIST, "-", "s", 4.4, 1.55),
    ]
    for ak, lab, col, ls, mk, ms, lw in series:
        ys = [ba[ak][k] for k in keys]
        ax1.plot(xs, ys, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mec="white", mew=0.4, label=lab, zorder=3)

    lb3 = ba["lb_4_1_agent_v10_3seed"]
    ys_lb = [lb3[k] for k in keys]
    sd_lb = [lb3[f"{k}_sd"] for k in keys]
    ax1.errorbar(xs, ys_lb, yerr=sd_lb, color=OURS, lw=2.1, marker="*", ms=8.5,
                 mfc=OURS, mec=OURS_DARK, mew=0.65, ecolor=OURS_DARK, elinewidth=0.9, capsize=2.2,
                 label="LB 4/1 (3-seed)", zorder=5)

    # Highlight >=128K gap
    y_dist_128 = ba["distilled_1_1_35m"]["ge128k"]
    y_orig11_128 = ba["orig_1_1"]["ge128k"]
    y_lb_128 = lb3["ge128k"]
    ax1.annotate("", xy=(3.08, y_lb_128 - 1.2), xytext=(3.08, y_dist_128 + 1.2),
                 arrowprops=dict(arrowstyle="<->", color=OURS_DARK, lw=1.1, mutation_scale=7.5), zorder=6)
    ax1.text(3.16, 0.5 * (y_lb_128 + y_dist_128),
             f"+{y_lb_128 - y_dist_128:.1f} pp\n(Dist: {y_dist_128 - y_orig11_128:+.1f})",
             fontsize=5.7, color=OURS_DARK, fontweight="bold", ha="left", va="center", linespacing=1.1,
             bbox=dict(facecolor="white", edgecolor=OURS_LIGHT, boxstyle="round,pad=0.22", lw=0.75))

    ax1.set_title("(b) Accuracy by Exogenous Context", fontsize=7.6, fontweight="bold", color=INK, pad=6)
    ax1.set_xlabel("Exogenous bucket (Orig 4/4 max prompt, 128K = 131,072 tok)", fontsize=6.5, labelpad=3)
    ax1.set_ylabel("Resolved (%)", fontsize=6.9, labelpad=2.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=6.2)
    ax1.set_xlim(-0.25, 4.18)
    ax1.set_ylim(28, 100)
    ax1.set_yticks([30, 50, 70, 90])
    ax1.grid(color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", labelsize=6.6)
    ax1.legend(loc="lower left", ncol=2, fontsize=5.5, frameon=True, facecolor="white",
               edgecolor="none", framealpha=0.92, handlelength=1.45, columnspacing=0.8, handletextpad=0.35)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.89, bottom=0.19, wspace=0.25)
    _save(fig, "fig_swe_pareto_causal")


def make_mechanism_decomp(d: dict) -> None:
    arms = d["full500"]["arms"]
    c239 = d["common_239"]["arms"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # --- Panel (a): Token-Inflation Tax (Tokens vs. Effective Throughput + Iso-Latency Rays) ---
    o44 = arms["orig_4_4"]
    o33 = arms["orig_3_3"]
    o22 = arms["orig_2_2"]
    o11 = arms["orig_1_1"]
    d11 = arms["distilled_1_1_35m"]
    v8 = arms["lb_4_1_v8"]
    v10 = arms["lb_4_1_agent_v10_3seed"]

    x_grid = np.linspace(23.5, 56.0, 100)
    for lat, lx, ly in [(110, 27.2, 247), (152, 33.8, 224), (198, 44.2, 225), (257, 52.8, 206)]:
        y_ray = x_grid * 1000.0 / lat
        mask = (y_ray >= 92) & (y_ray <= 332)
        ax0.plot(x_grid[mask], y_ray[mask], "--", color="#CCCCCC", lw=0.85, zorder=1)
        ax0.text(lx, ly, f"{lat}s", fontsize=5.6, color="#888888", ha="center", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.8))

    # Plot arms
    nat_list = [o44, o33, o22, o11]
    ax0.scatter([a["mean_gen_tok_k"] for a in nat_list], [a["eff_tps"] for a in nat_list],
                s=34, color=NAT, edgecolor="white", lw=0.65, zorder=4)
    ax0.scatter([d11["mean_gen_tok_k"]], [d11["eff_tps"]],
                marker="s", s=44, color=DIST, edgecolor="white", lw=0.7, zorder=5)
    ax0.scatter([v8["mean_gen_tok_k"]], [v8["eff_tps"]],
                marker="o", s=38, color=OURS_LIGHT, edgecolor=OURS_DARK, lw=0.95, zorder=5)
    ax0.scatter([v10["mean_gen_tok_k"]], [v10["eff_tps"]],
                marker="*", s=125, color=OURS, edgecolor=OURS_DARK, lw=0.85, zorder=6)

    # Arrows along the ~281 tok/s 1-pass hardware row
    ax0.annotate("", xy=(d11["mean_gen_tok_k"] + 1.1, d11["eff_tps"]),
                 xytext=(o11["mean_gen_tok_k"] - 1.1, o11["eff_tps"]),
                 arrowprops=dict(arrowstyle="-|>", color=DIST, ls="--", lw=1.1, mutation_scale=8.0), zorder=4)
    ax0.annotate("", xy=(v8["mean_gen_tok_k"] + 1.1, v8["eff_tps"]),
                 xytext=(d11["mean_gen_tok_k"] - 1.1, d11["eff_tps"]),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=1.45, mutation_scale=8.5), zorder=5)
    ax0.annotate("", xy=(v10["mean_gen_tok_k"] + 1.3, v10["eff_tps"]),
                 xytext=(v8["mean_gen_tok_k"] - 1.1, v8["eff_tps"]),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=1.45, mutation_scale=8.5), zorder=5)

    pct_cut = (1.0 - v10["mean_gen_tok_k"] / d11["mean_gen_tok_k"]) * 100.0
    ax0.text(41.5, 315.5,
             f"Same ~281 tok/s row: −{pct_cut:.0f}% tokens\n"
             f"(Common-239: {c239['distilled_1_1_35m']['gen_tok']/1000:.1f}K → {c239['lb_4_1_agent_v10_s42']['gen_tok']/1000:.1f}K)",
             fontsize=5.8, color=OURS_DARK, fontweight="bold", ha="center", va="center", linespacing=1.12,
             bbox=dict(facecolor="white", edgecolor=OURS_LIGHT, boxstyle="round,pad=0.25", lw=0.8))

    # Labels below the 281 tok/s row
    ax0.text(v10["mean_gen_tok_k"], 265, f"LB 4/1\n({v10['mean_llm_s']:.0f}s)",
             fontsize=5.8, color=OURS_DARK, fontweight="bold", ha="center", va="top", linespacing=1.05,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.88))
    ax0.text(v8["mean_gen_tok_k"], 265, f"Stage-1\n({v8['mean_llm_s']:.0f}s)",
             fontsize=5.5, color=OURS_DARK, ha="center", va="top", linespacing=1.05,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.88))
    ax0.text(d11["mean_gen_tok_k"], 265, f"Dist 1/1\n({d11['mean_llm_s']:.0f}s)",
             fontsize=5.7, color=DIST, fontweight="bold", ha="center", va="top", linespacing=1.05,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.88))
    ax0.text(o11["mean_gen_tok_k"], 265, f"Orig 1/1\n({o11['mean_llm_s']:.0f}s)",
             fontsize=5.6, color=NAT, ha="center", va="top", linespacing=1.05,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.88))

    ax0.text(o22["mean_gen_tok_k"] + 1.1, o22["eff_tps"], f"Orig 2/2 ({o22['mean_llm_s']:.0f}s)",
             fontsize=5.7, color=NAT, ha="left", va="center")
    ax0.text(o33["mean_gen_tok_k"] + 1.1, o33["eff_tps"], f"Orig 3/3 ({o33['mean_llm_s']:.0f}s)",
             fontsize=5.7, color=NAT, ha="left", va="center")
    ax0.text(o44["mean_gen_tok_k"] + 1.1, o44["eff_tps"], f"Orig 4/4 ({o44['mean_llm_s']:.0f}s)",
             fontsize=5.7, color=NAT, ha="left", va="center")

    ax0.set_title("(a) Token-Inflation Tax (All 7 Arms)", fontsize=7.6, fontweight="bold", color=INK, pad=6)
    ax0.set_xlabel("Mean generated tokens per task (K)", fontsize=6.9, labelpad=3)
    ax0.set_ylabel("Effective throughput (tok/s)", fontsize=6.9, labelpad=2.5)
    ax0.set_xlim(24.0, 56.5)
    ax0.set_ylim(95, 338)
    ax0.set_yticks([100, 150, 200, 250, 300])
    ax0.grid(color=GRID, lw=0.6)
    ax0.set_axisbelow(True)
    ax0.tick_params(labelsize=6.6)

    # --- Panel (b): End-to-End GPU-Seconds per Solved Issue ---
    bar_spec = [
        ("LB 4/1 (3-seed)", v10["cost_per_solved_s"], v10["cost_per_solved_sd"], OURS, OURS_DARK, True),
        ("LB 4/1 Stage-1 (0 SWE)", v8["cost_per_solved_s"], 0.0, OURS_LIGHT, OURS_DARK, False),
        ("Orig 2/2", o22["cost_per_solved_s"], 0.0, "#7A7A7A", NAT, False),
        ("Distilled 1/1 (35M tok)", d11["cost_per_solved_s"], 0.0, DIST, "#1E5AA8", False),
        ("Orig 3/3", o33["cost_per_solved_s"], 0.0, "#7A7A7A", NAT, False),
        ("Orig 1/1", o11["cost_per_solved_s"], 0.0, "#7A7A7A", NAT, False),
        ("Orig 4/4", o44["cost_per_solved_s"], 0.0, "#555555", INK, False),
    ]
    ys = np.arange(len(bar_spec))
    for i, (lab, val, sd, fc, ec, is_hero) in enumerate(bar_spec):
        ax1.barh(i, val, height=0.62, color=fc, edgecolor=ec, lw=0.95 if is_hero else 0.7, zorder=3)
        if sd > 0:
            ax1.errorbar([val], [i], xerr=[[sd], [sd]], fmt="none", ecolor=OURS_DARK, elinewidth=1.0, capsize=2.3, zorder=5)
            txt = f"{val:.1f}s ({v10['delta_cost_vs_44_pct']:.1f}%)"
            ax1.text(val + sd + 9.5, i, txt, fontsize=6.0, color=OURS_DARK, fontweight="bold", va="center", ha="left")
        else:
            tcol = DIST if "Distilled" in lab else (OURS_DARK if "LB" in lab else NAT)
            ax1.text(val + 6.0, i, f"{val:.1f}s", fontsize=5.9, color=tcol,
                     fontweight="bold" if "Distilled" in lab else "normal", va="center", ha="left")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([b[0] for b in bar_spec], fontsize=6.2)
    ax1.set_title("(b) Cost per Solved Issue (Full 500)", fontsize=7.6, fontweight="bold", color=INK, pad=6)
    ax1.set_xlabel("Expected LLM GPU-seconds / solved (lower is better)", fontsize=6.7, labelpad=3)
    ax1.set_xlim(0, 440)
    ax1.set_xticks([0, 100, 200, 300, 400])
    ax1.xaxis.grid(True, color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="x", labelsize=6.6)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.19, wspace=0.40)
    _save(fig, "fig_swe_mechanism_decomp")


def main() -> None:
    _setup_rc()
    d = json.loads(DATA_PATH.read_text())
    make_pareto_causal(d)
    make_mechanism_decomp(d)


if __name__ == "__main__":
    main()
