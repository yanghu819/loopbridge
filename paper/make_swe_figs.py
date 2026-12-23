"""Generate publication-grade vector PDF + 300-DPI PNG SWE-bench Verified figures from JSON.

Reads strictly from `inkling/results/eval_swebench_verified.json` (zero hardcoded numbers):
  - paper/figs/fig_swe_pareto_causal.{pdf,png}
  - paper/figs/fig_swe_mechanism_decomp.{pdf,png}

Usage:
  uv run --with numpy --with matplotlib python paper/make_swe_figs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import fig_style as fs  # noqa: E402

DATA_PATH = ROOT / "inkling" / "results" / "eval_swebench_verified.json"
OUT_DIR = ROOT / "paper" / "figs"


def _save(fig, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print("wrote", out)
    plt.close(fig)


def make_pareto_causal(d: dict) -> None:
    arms = d["full500"]["arms"]
    bkt = d["exogenous_buckets"]
    ba = bkt["arms"]
    bn = bkt["n_by_bucket"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(6.55, 2.52), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Full 500 Pareto Frontier & Equal-Budget Causal Control ---
    o44 = arms["orig_4_4"]
    o33 = arms["orig_3_3"]
    o22 = arms["orig_2_2"]
    o11 = arms["orig_1_1"]
    d11 = arms["distilled_1_1_35m"]
    v8 = arms["lb_4_1_v8"]
    v10 = arms["lb_4_1_agent_v10_3seed"]

    # Full symmetric trajectory (4/4 -> 3/3 -> 2/2 -> 1/1) exposes backward 1/1 token-inflation bend
    sym_x = [o44["mean_llm_s"], o33["mean_llm_s"], o22["mean_llm_s"], o11["mean_llm_s"]]
    sym_y = [o44["resolved_pct"], o33["resolved_pct"], o22["resolved_pct"], o11["resolved_pct"]]
    ax0.plot(sym_x, sym_y, "--", color="#B8B8B8", lw=1.25, zorder=2)

    # Empirical 2-point Full-500 Pareto frontier (LB 4/1 -> Orig 3/3)
    ax0.plot([v10["mean_llm_s"], o33["mean_llm_s"]], [v10["resolved_pct"], o33["resolved_pct"]],
             "-", color=fs.OURS, lw=2.1, zorder=3)

    # Native symmetric points
    ax0.scatter(sym_x, sym_y, s=30, color=fs.NAT, edgecolor="white", lw=0.6, zorder=4)
    # Distilled 1/1 (35M)
    ax0.scatter([d11["mean_llm_s"]], [d11["resolved_pct"]],
                marker="s", s=38, color=fs.DIST, edgecolor="white", lw=0.65, zorder=5)
    # LB 4/1 Stage-1 (0 SWE)
    ax0.scatter([v8["mean_llm_s"]], [v8["resolved_pct"]],
                marker="o", s=34, color=fs.OURS_LIGHT, edgecolor=fs.OURS_DARK, lw=0.9, zorder=5)
    # LB 4/1 Stage-2 (3-seed mean + min-max bars)
    x_lo = v10["mean_llm_s"] - v10["llm_s_minmax"][0]
    x_hi = v10["llm_s_minmax"][1] - v10["mean_llm_s"]
    y_lo = v10["resolved_pct"] - v10["resolved_minmax"][0]
    y_hi = v10["resolved_minmax"][1] - v10["resolved_pct"]
    ax0.errorbar(
        [v10["mean_llm_s"]], [v10["resolved_pct"]],
        xerr=[[x_lo], [x_hi]], yerr=[[y_lo], [y_hi]],
        fmt="*", ms=10.8, color=fs.OURS, markeredgecolor=fs.OURS_DARK, markeredgewidth=0.75,
        ecolor=fs.OURS_DARK, elinewidth=0.95, capsize=2.2, zorder=6,
    )

    # Arrows: Orig 1/1 -> Distilled 1/1 (data only) and Distilled 1/1 -> LB 4/1 (bridge, curved clear of Stage-1)
    ax0.annotate("", xy=(d11["mean_llm_s"] + 3.2, d11["resolved_pct"] - 0.8),
                 xytext=(o11["mean_llm_s"] - 3.2, o11["resolved_pct"] + 0.8),
                 arrowprops=dict(arrowstyle="-|>", color=fs.DIST, ls="--", lw=1.1, mutation_scale=8.0), zorder=4)
    ax0.annotate("", xy=(v10["mean_llm_s"] + 4.5, v10["resolved_pct"] - 1.2),
                 xytext=(d11["mean_llm_s"] - 4.5, d11["resolved_pct"] + 0.3),
                 arrowprops=dict(arrowstyle="-|>", color=fs.OURS_DARK, lw=1.55, mutation_scale=9.0,
                                 connectionstyle="arc3,rad=-0.16"), zorder=5)

    # Clean direct labels (no bordered callout boxes, >=6.4 pt, opaque halos over lines)
    ax0.text(90.0, 78.8,
             f"LB 4/1 (3-seed): {v10['resolved_pct']:.1f}±{v10['resolved_sd']:.1f}% ({v10['mean_llm_s']:.0f}s)\n"
             f"{v10['spd_vs_33']:.2f}× vs. 3/3 · {v10['spd_vs_44']:.2f}× vs. 4/4",
             fontsize=6.4, color=fs.OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.14,
             bbox=fs.HALO_TIGHT, zorder=7)
    ax0.annotate("", xy=(v10["mean_llm_s"], v10["resolved_pct"] + 1.15),
                 xytext=(112.0, 78.6),
                 arrowprops=dict(arrowstyle="-", color=fs.OURS_DARK, lw=0.6), zorder=6)

    ax0.text(v8["mean_llm_s"] + 2.2, v8["resolved_pct"] - 1.2,
             f"Stage-1\n({v8['resolved_pct']:.1f}%)",
             fontsize=6.0, color=fs.OURS_DARK, ha="left", va="top", linespacing=1.05, bbox=fs.HALO_TIGHT, zorder=7)
    ax0.text(o33["mean_llm_s"] + 1.5, o33["resolved_pct"] + 1.3,
             f"Orig 3/3: {o33['resolved_pct']:.1f}% ({o33['mean_llm_s']:.0f}s)",
             fontsize=6.4, color=fs.INK, fontweight="bold", ha="left", va="bottom", bbox=fs.HALO_TIGHT, zorder=7)
    ax0.text(o44["mean_llm_s"], o44["resolved_pct"] - 1.4,
             f"Orig 4/4\n{o44['resolved_pct']:.1f}%",
             fontsize=6.2, color=fs.NAT, ha="center", va="top", linespacing=1.08, bbox=fs.HALO_TIGHT, zorder=7)
    ax0.text(o22["mean_llm_s"] + 4.5, o22["resolved_pct"] - 0.1,
             f"Orig 2/2: {o22['resolved_pct']:.1f}%",
             fontsize=6.2, color=fs.NAT, ha="left", va="center", bbox=fs.HALO_TIGHT, zorder=7)
    ax0.text(d11["mean_llm_s"] + 5.5, d11["resolved_pct"] + 0.3,
             f"Distilled 1/1 (35M)\n{d11['resolved_pct']:.1f}% ({d11['mean_llm_s']:.0f}s)",
             fontsize=6.2, color=fs.DIST_DARK, fontweight="bold", ha="left", va="center", linespacing=1.08,
             bbox=fs.HALO_TIGHT, zorder=7)
    ax0.text(o11["mean_llm_s"] + 5.0, o11["resolved_pct"] + 0.2,
             f"Orig 1/1: {o11['resolved_pct']:.1f}% ({o11['mean_llm_s']:.0f}s)",
             fontsize=6.1, color=fs.NAT, ha="left", va="center", linespacing=1.08, bbox=fs.HALO_TIGHT, zorder=7)

    # Place delta cleanly in open space beside the curved Distilled -> LB 4/1 arrow
    assert float(v10["mcnemar_p_max_vs_dist11"]) < 1e-4, f"Unexpected McNemar p: {v10['mcnemar_p_max_vs_dist11']}"
    ax0.text(122.0, 64.2,
             f"+{v10['delta_vs_dist11_pp']:.1f} pp* ($p < 10^{{-4}}$)\n{v10['spd_vs_dist11']:.2f}× faster",
             fontsize=6.2, color=fs.OURS_DARK, fontweight="bold", ha="center", va="top", linespacing=1.12,
             bbox=fs.HALO_TIGHT, zorder=7)

    ax0.set_title("(a) Full 500 Resolution vs. Model Time", fontsize=8.0, fontweight="bold", color=fs.INK, pad=5.5)
    ax0.set_xlabel("Mean model seconds per attempt (s, ← faster)", fontsize=7.2, labelpad=2.8)
    ax0.set_ylabel("SWE-bench Verified resolved (%)", fontsize=7.3, labelpad=2.5)
    ax0.set_xlim(78, 278)
    ax0.set_ylim(55.0, 84.5)
    ax0.set_xticks([100, 140, 180, 220, 260])
    ax0.set_yticks([60, 65, 70, 75, 80])
    fs.style_axes(ax0)
    ax0.tick_params(labelsize=6.8)

    # --- Panel (b): Exogenous Context-Length Scaling ---
    xs = np.arange(4)
    keys = ["lt32k", "32_64k", "64_128k", "ge128k"]
    xlabels = [
        f"<32K\n(N={bn['lt32k']})",
        f"32–64K\n(N={bn['32_64k']})",
        f"64–128K\n(N={bn['64_128k']})",
        f"≥128K\n(N={bn['ge128k']})",
    ]
    # Visually quiet Orig 3/3 and 2/2 so Orig 4/4, LB 4/1, Distilled 1/1, Orig 1/1 stand out clearly
    series = [
        ("orig_4_4", "Orig 4/4", fs.NAT, "-", "o", 3.6, 1.3, 1.0, 3),
        ("orig_3_3", "Orig 3/3", fs.NAT_MID, "--", "^", 2.8, 0.9, 0.55, 2),
        ("orig_2_2", "Orig 2/2", fs.NAT_LIGHT, ":", "D", 2.7, 0.9, 0.55, 2),
        ("orig_1_1", "Orig 1/1", fs.NAT_LIGHT, "-.", "v", 3.4, 1.15, 0.85, 3),
        ("distilled_1_1_35m", "Distilled 1/1", fs.DIST, "-", "s", 4.0, 1.55, 1.0, 4),
    ]
    for ak, lab, col, ls, mk, ms, lw, alp, zo in series:
        ys = [ba[ak][k] for k in keys]
        ax1.plot(xs, ys, ls=ls, color=col, lw=lw, alpha=alp, marker=mk, ms=ms, mec="white", mew=0.4, label=lab, zorder=zo)

    lb3 = ba["lb_4_1_agent_v10_3seed"]
    ys_lb = [lb3[k] for k in keys]
    sd_lb = [lb3[f"{k}_sd"] for k in keys]
    ax1.errorbar(xs, ys_lb, yerr=sd_lb, color=fs.OURS, lw=1.95, marker="*", ms=6.8,
                 mfc=fs.OURS, mec=fs.OURS_DARK, mew=0.55, ecolor=fs.OURS_DARK, elinewidth=0.9, capsize=2.0,
                 label="LB 4/1 (3-seed)", zorder=5)

    # Clean >=128K gap annotation shifted strictly clear of x=3.0 SD whisker
    y_dist_128 = ba["distilled_1_1_35m"]["ge128k"]
    y_orig11_128 = ba["orig_1_1"]["ge128k"]
    y_lb_128 = lb3["ge128k"]
    ax1.annotate("", xy=(3.18, y_lb_128 - 1.0), xytext=(3.18, y_dist_128 + 1.0),
                 arrowprops=dict(arrowstyle="<->", color=fs.OURS_DARK, lw=1.1, mutation_scale=7.5), zorder=6)
    ax1.text(3.25, 0.5 * (y_lb_128 + y_dist_128),
             f"+{y_lb_128 - y_dist_128:.1f} pp",
             fontsize=6.4, color=fs.OURS_DARK, fontweight="bold", ha="left", va="center",
             bbox=fs.HALO_TIGHT, zorder=7)

    ax1.set_title("(b) Resolution by Reference Prompt Length", fontsize=8.0, fontweight="bold", color=fs.INK, pad=5.5)
    ax1.set_xlabel("Max prompt length under Original 4/4", fontsize=7.1, labelpad=2.8)
    ax1.set_ylabel("Resolved (%)", fontsize=7.3, labelpad=2.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=6.5)
    ax1.set_xlim(-0.22, 3.96)
    ax1.set_ylim(28, 100)
    ax1.set_yticks([30, 50, 70, 90])
    fs.style_axes(ax1)
    ax1.tick_params(axis="y", labelsize=6.8)
    ax1.legend(loc="lower left", ncol=2, fontsize=6.0, frameon=True, facecolor="white",
               edgecolor="none", framealpha=0.94, handlelength=1.40, columnspacing=1.05,
               handletextpad=0.32, markerscale=0.72)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.20, wspace=0.24)
    _save(fig, "fig_swe_pareto_causal")


def make_mechanism_decomp(d: dict) -> None:
    arms = d["full500"]["arms"]
    c239 = d["common_239"]["arms"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(6.55, 2.46), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # --- Panel (a): Token-Inflation Tax (Tokens vs. Effective Throughput + Iso-Latency Rays) ---
    o44 = arms["orig_4_4"]
    o33 = arms["orig_3_3"]
    o22 = arms["orig_2_2"]
    o11 = arms["orig_1_1"]
    d11 = arms["distilled_1_1_35m"]
    v8 = arms["lb_4_1_v8"]
    v10 = arms["lb_4_1_agent_v10_3seed"]

    x_grid = np.linspace(24.0, 56.5, 160)
    ray_specs = [
        (round(v10["mean_llm_s"]), 26.8, 244),
        (round(o22["mean_llm_s"]), 32.5, 214),
        (round(o33["mean_llm_s"]), 43.8, 221),
        (round(o44["mean_llm_s"]), 53.0, 206),
    ]
    for lat, lx, ly in ray_specs:
        y_ray = x_grid * 1000.0 / lat
        mask = (y_ray >= 95) & (y_ray <= 336)
        ax0.plot(x_grid[mask], y_ray[mask], "--", color="#D4D4D4", lw=0.8, zorder=1)
        ax0.text(lx, ly, f"{lat}s", fontsize=6.0, color="#828282", ha="center", va="center",
                 bbox=fs.HALO_TIGHT)

    # Plot arms
    nat_list = [o44, o33, o22, o11]
    ax0.scatter([a["mean_gen_tok_k"] for a in nat_list], [a["eff_tps"] for a in nat_list],
                s=30, color=fs.NAT, edgecolor="white", lw=0.6, zorder=4)
    ax0.scatter([d11["mean_gen_tok_k"]], [d11["eff_tps"]],
                marker="s", s=38, color=fs.DIST, edgecolor="white", lw=0.65, zorder=5)
    ax0.scatter([v8["mean_gen_tok_k"]], [v8["eff_tps"]],
                marker="o", s=34, color=fs.OURS_LIGHT, edgecolor=fs.OURS_DARK, lw=0.9, zorder=5)
    ax0.scatter([v10["mean_gen_tok_k"]], [v10["eff_tps"]],
                marker="*", s=115, color=fs.OURS, edgecolor=fs.OURS_DARK, lw=0.75, zorder=6)

    # Horizontal-aligned arrows along the 1-pass hardware row (computed from JSON)
    mean_1p_tps = float(np.mean([a["eff_tps"] for a in (o11, d11, v8, v10)]))
    y_row = mean_1p_tps
    ax0.annotate("", xy=(d11["mean_gen_tok_k"] + 1.2, y_row),
                 xytext=(o11["mean_gen_tok_k"] - 1.2, y_row),
                 arrowprops=dict(arrowstyle="-|>", color=fs.DIST, ls="--", lw=1.05, mutation_scale=7.5), zorder=4)
    ax0.annotate("", xy=(v8["mean_gen_tok_k"] + 1.2, y_row),
                 xytext=(d11["mean_gen_tok_k"] - 1.2, y_row),
                 arrowprops=dict(arrowstyle="-|>", color=fs.OURS_DARK, lw=1.4, mutation_scale=8.0), zorder=5)
    ax0.annotate("", xy=(v10["mean_gen_tok_k"] + 1.4, y_row),
                 xytext=(v8["mean_gen_tok_k"] - 1.2, y_row),
                 arrowprops=dict(arrowstyle="-|>", color=fs.OURS_DARK, lw=1.4, mutation_scale=8.0), zorder=5)

    pct_cut = (1.0 - v10["mean_gen_tok_k"] / d11["mean_gen_tok_k"]) * 100.0
    halo_solid = dict(facecolor="white", edgecolor="none", alpha=0.96, pad=0.20)
    ax0.text(40.5, 319.0,
             f"1-pass (~{mean_1p_tps:.0f} tok/s): −{pct_cut:.0f}% tokens vs. Distilled 1/1",
             fontsize=6.2, color=fs.OURS_DARK, fontweight="bold", ha="center", va="center",
             bbox=halo_solid, zorder=7)

    # Clean labels below the 1-pass row with opaque halos over iso-latency rays
    ax0.text(v10["mean_gen_tok_k"], 265, f"LB 4/1\n({v10['mean_llm_s']:.0f}s)",
             fontsize=6.3, color=fs.OURS_DARK, fontweight="bold", ha="center", va="top", linespacing=1.06, bbox=halo_solid, zorder=7)
    ax0.text(v8["mean_gen_tok_k"], 265, f"Stage-1\n({v8['mean_llm_s']:.0f}s)",
             fontsize=6.0, color=fs.OURS_DARK, ha="center", va="top", linespacing=1.06, bbox=halo_solid, zorder=7)
    ax0.text(d11["mean_gen_tok_k"], 265, f"Dist 1/1\n({d11['mean_llm_s']:.0f}s)",
             fontsize=6.2, color=fs.DIST_DARK, fontweight="bold", ha="center", va="top", linespacing=1.06, bbox=halo_solid, zorder=7)
    ax0.text(o11["mean_gen_tok_k"], 265, f"Orig 1/1\n({o11['mean_llm_s']:.0f}s)",
             fontsize=6.1, color=fs.NAT, ha="center", va="top", linespacing=1.06, bbox=halo_solid, zorder=7)

    # Clean multi-pass labels directly on their labeled iso-latency rays (no duplicate latency suffix)
    ax0.text(o22["mean_gen_tok_k"] + 1.3, o22["eff_tps"] - 4.0, "Orig 2/2",
             fontsize=6.2, color=fs.NAT, ha="left", va="top", bbox=halo_solid, zorder=7)
    ax0.text(o33["mean_gen_tok_k"] + 1.3, o33["eff_tps"] - 4.0, "Orig 3/3",
             fontsize=6.2, color=fs.NAT, ha="left", va="top", bbox=halo_solid, zorder=7)
    ax0.text(o44["mean_gen_tok_k"] + 1.3, o44["eff_tps"] - 3.5, "Orig 4/4",
             fontsize=6.2, color=fs.NAT, ha="left", va="top", bbox=halo_solid, zorder=7)

    ax0.set_title("(a) Token-Inflation Tax (All 7 Arms)", fontsize=8.0, fontweight="bold", color=fs.INK, pad=6)
    ax0.set_xlabel("Mean generated tokens per task (K)", fontsize=7.3, labelpad=3)
    ax0.set_ylabel("Effective throughput (tok/s)", fontsize=7.3, labelpad=2.5)
    ax0.set_xlim(24.0, 56.5)
    ax0.set_ylim(95, 336)
    ax0.set_yticks([100, 150, 200, 250, 300])
    fs.style_axes(ax0)
    ax0.tick_params(labelsize=6.8)

    # --- Panel (b): End-to-End GPU-Seconds per Solved Issue (clean borderless flat bars) ---
    bar_spec = [
        ("LB 4/1 (3-seed)", v10["cost_per_solved_s"], v10["cost_per_solved_sd"], fs.OURS),
        ("LB 4/1 Stage-1", v8["cost_per_solved_s"], 0.0, fs.OURS_LIGHT),
        ("Orig 2/2", o22["cost_per_solved_s"], 0.0, fs.NAT_LIGHT),
        ("Distilled 1/1", d11["cost_per_solved_s"], 0.0, fs.DIST),
        ("Orig 3/3", o33["cost_per_solved_s"], 0.0, fs.NAT_LIGHT),
        ("Orig 1/1", o11["cost_per_solved_s"], 0.0, fs.NAT_LIGHT),
        ("Orig 4/4", o44["cost_per_solved_s"], 0.0, fs.NAT),
    ]
    ys = np.arange(len(bar_spec))
    for i, (lab, val, sd, fc) in enumerate(bar_spec):
        ax1.barh(i, val, height=0.60, color=fc, edgecolor="none", zorder=3)
        if sd > 0:
            ax1.errorbar([val], [i], xerr=[[sd], [sd]], fmt="none", ecolor=fs.OURS_DARK, elinewidth=1.0, capsize=2.2, zorder=5)
            delta_str = f"{v10['delta_cost_vs_44_pct']:.1f}%".replace("-", "−")
            txt = f"{val:.1f}s ({delta_str} vs. 4/4)"
            ax1.text(val + sd + 8.0, i, txt, fontsize=6.2, color=fs.OURS_DARK, fontweight="bold", va="center", ha="left")
        else:
            tcol = fs.DIST_DARK if "Distilled" in lab else (fs.OURS_DARK if "LB" in lab else fs.NAT)
            ax1.text(val + 6.0, i, f"{val:.1f}s", fontsize=6.4, color=tcol,
                     fontweight="bold" if "Distilled" in lab else "normal", va="center", ha="left")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([b[0] for b in bar_spec], fontsize=6.8)
    ax1.set_title("(b) Model Time per Resolution (Full 500)", fontsize=8.0, fontweight="bold", color=fs.INK, pad=5.5)
    ax1.set_xlabel("Expected model seconds per resolution (← lower)", fontsize=7.0, labelpad=2.8)
    ax1.set_xlim(0, 485)
    ax1.set_xticks([0, 100, 200, 300, 400])
    fs.style_axes(ax1, grid_axis="x")
    ax1.tick_params(axis="x", labelsize=6.8)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.20, wspace=0.31)
    _save(fig, "fig_swe_mechanism_decomp")


def main() -> None:
    fs.apply_paper_style(base_font=7.8)
    d = json.loads(DATA_PATH.read_text())
    make_pareto_causal(d)
    make_mechanism_decomp(d)


if __name__ == "__main__":
    main()
