"""Generate light & dark 2x2 README hero charts matching Figure 1:
  (a) 26.4B SWE-bench Verified (Full 500, 3-seed) vs. LLM wall speedup,
  (b) 26.4B Search & Tool Agents (BrowseComp-Plus & tau2-bench, 29,944 eps) vs. wall speedup,
  (c) 26.4B Single-Turn (3-Bench Official top_p=1.0 avg@4) vs. 128K B=4 decode speedup,
  (d) 2.6B Dense Ouro (11-Bench Avg) vs. E2E token speedup.

usage: uv run --with numpy --with matplotlib python docs/assets/make_teaser.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ouro" / "scripts"))
import paper_figs  # noqa: E402

PN = paper_figs.PN
INKL = paper_figs._load_inkling_teaser_data()
OUT_DIR = Path(__file__).resolve().parent
TIMED = ["GSM8K", "MATH-500", "BBH", "MMLU-Pro"]

THEMES = {
    "light": dict(
        out="teaser_horizontal.png",
        bg="#FFFFFF", ours="#EB6834", ours_dark="#C84314", dist="#2A78D6",
        nat="#4D4D4D", nat_light="#9A9A9A", ink="#1A1A1A", spine="#4D4D4D", grid="#EDEDED",
    ),
    "dark": dict(
        out="teaser_horizontal_dark.png",
        bg="#0D1117", ours="#F27A49", ours_dark="#FF9A6C", dist="#58A6FF",
        nat="#CBD5E1", nat_light="#64748B", ink="#F8FAFC", spine="#475569", grid="#1E293B",
    ),
}


def _time(task, cond):
    return next(r for r in PN["time_breakdown"]
                if r["task"] == task and r["cond"] == cond and r.get("model", "Ouro-2.6B") == "Ouro-2.6B")


def draw(theme):
    c = THEMES[theme]
    plt.rcParams.update({
        "font.size": 8.4, "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.75, "axes.edgecolor": c["spine"],
        "axes.facecolor": c["bg"], "figure.facecolor": c["bg"],
        "xtick.color": c["nat"], "ytick.color": c["nat"], "axes.labelcolor": c["ink"],
        "savefig.dpi": 300,
    })

    rows = PN["aligned_cells"]
    avg_cell = {f"native{n}": float(np.mean([r[f"native{n}"] for r in rows])) for n in (1, 2, 3, 4)}
    for n in (1, 2):
        avg_cell[f"a4{n}"] = float(np.mean([r[f"a4{n}"] for r in rows]))

    def e2e_tps(cond):
        rs = [_time(t, cond) for t in TIMED]
        return sum(r["out_tokens"] for r in rs) / sum(r["total_s"] for r in rs)

    tps_base = e2e_tps("native4st")
    ouro_ceil = avg_cell["native4"]
    ouro_nat = [(e2e_tps(f"native{n}st") / tps_base, avg_cell[f"native{n}"], f"{n}/{n}") for n in (4, 3, 2, 1)]
    ouro_lb = [(e2e_tps(f"a4x{n}pm") / tps_base, avg_cell[f"a4{n}"], f"4/{n}") for n in (2, 1)]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.55))
    ax_swe, ax_mt, ax_st, ax_ou = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    def _draw_pareto(ax, ceil_y, nat, lb, shade_nat, title, xlabel, ylabel, xlim, ylim, xticks, yticks, nat_offs):
        nx, ny = [p[0] for p in nat], [p[1] for p in nat]
        lx, ly = [p[0] for p in lb], [p[1] for p in lb]
        snx, sny = [p[0] for p in shade_nat], [p[1] for p in shade_nat]
        ax.axhline(ceil_y, color=c["nat"], lw=1.0, ls=":", alpha=0.75, zorder=1)
        if lx and snx:
            ax.fill(lx + snx[::-1], ly + sny[::-1], color=c["ours"], alpha=0.085, lw=0, zorder=1)
        ax.plot(nx, ny, "--", color=c["nat_light"], lw=1.55, zorder=2)
        ax.scatter(nx, ny, s=38, color=c["nat"], edgecolor=c["bg"], lw=0.65, zorder=4)
        for x, y, lab in nat:
            ox, oy, ha = nat_offs[lab]
            ax.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points",
                        fontsize=7.6, color=c["nat"], ha=ha, va="center")
        if lx:
            ax.plot(lx, ly, "-", color=c["ours"], lw=2.3, zorder=3)
            ax.scatter(lx, ly, marker="s", s=48, color=c["ours"], edgecolor=c["bg"], lw=0.65, zorder=5)
        ax.set_title(title, fontsize=8.9, color=c["ink"], fontweight="bold", pad=6.0)
        ax.set_xlabel(xlabel, fontsize=7.9, color=c["ink"], labelpad=3.0)
        ax.set_ylabel(ylabel, fontsize=8.0, color=c["ink"], labelpad=2.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:.1f}×" for t in xticks])
        ax.set_yticks(yticks)
        ax.grid(color=c["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.5)

    # Panel (a): 26.4B SWE-bench Verified
    swe = INKL["swe"]
    swe_nat, swe_dist, swe_v10 = swe["nat"], swe["dist"], swe["v10"]
    swe_ceil = swe_nat[0][1]
    _draw_pareto(
        ax_swe, swe_ceil, swe_nat, [], [],
        title="(a) 26.4B SWE-bench Verified (N=500, 3-seed)",
        xlabel="LLM wall speedup vs. 4/4 (×)", ylabel="Resolved (%)",
        xlim=(0.86, 2.60), ylim=(54.5, 81.5),
        xticks=[1.0, 1.4, 1.8, 2.2, 2.6], yticks=[55, 60, 65, 70, 75, 80],
        nat_offs={"4/4": (0, 9.5, "center"), "3/3": (0, 9.5, "center"),
                  "2/2": (7, -8.0, "left"), "1/1": (-8, -1.0, "right")},
    )
    ax_swe.text(2.57, swe_ceil + 0.9, f"4/4: {swe_ceil:.1f}%",
                fontsize=6.8, color=c["nat"], fontweight="bold", ha="right", va="bottom")
    ax_swe.plot([swe_nat[1][0], swe_v10[0]], [swe_nat[1][1], swe_v10[1]],
                "-", color=c["ours"], lw=2.3, zorder=3)
    ax_swe.scatter([swe_dist[0]], [swe_dist[1]], marker="s", s=50, color=c["dist"], edgecolor=c["bg"], lw=0.7, zorder=5)
    ax_swe.annotate(f"Dist 1/1 (35M)\n{swe_dist[1]:.1f}% ({swe_dist[0]:.2f}×)",
                    (swe_dist[0], swe_dist[1]), xytext=(10, -16), textcoords="offset points",
                    fontsize=6.8, color=c["dist"], fontweight="bold", ha="left", va="top", linespacing=1.1,
                    bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.88, pad=0.2), zorder=6)
    x_lo = swe_v10[0] - swe["v10_spd_minmax"][0]
    x_hi = swe["v10_spd_minmax"][1] - swe_v10[0]
    y_lo = swe_v10[1] - swe["v10_acc_minmax"][0]
    y_hi = swe["v10_acc_minmax"][1] - swe_v10[1]
    ax_swe.errorbar(
        [swe_v10[0]], [swe_v10[1]], xerr=[[x_lo], [x_hi]], yerr=[[y_lo], [y_hi]],
        fmt="*", ms=12.0, color=c["ours"], mfc=c["ours"], mec=c["ours_dark"], mew=0.8,
        ecolor=c["ours_dark"], elinewidth=1.0, capsize=2.5, zorder=6,
    )
    ax_swe.annotate("", xy=(swe_v10[0] - 0.08, swe_v10[1] - 0.9), xytext=(swe_dist[0] + 0.05, swe_dist[1] + 0.9),
                    arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.4, mutation_scale=9.0), zorder=5)
    ax_swe.annotate(
        f"4/1 (3-seed): {swe_v10[1]:.1f}±{swe['v10_sd']:.1f}%\n(+{swe['v10_delta_dist']:.1f}* vs. Dist, {swe['v10_spd_33']:.2f}× vs. 3/3)",
        (swe_v10[0], swe_v10[1]), xytext=(22, -28), textcoords="offset points",
        fontsize=6.6, color=c["ours_dark"], fontweight="bold", ha="right", va="top", linespacing=1.12,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.92, pad=0.22),
        arrowprops=dict(arrowstyle="-", color=c["ours_dark"], lw=0.6, shrinkA=0, shrinkB=4.5), zorder=6,
    )

    # Panel (b): 26.4B Search & Tool Agents
    mt_ceil, mt_nat, mt_lb = INKL["mt_nat"][0][1], INKL["mt_nat"], INKL["mt_lb"]
    _draw_pareto(
        ax_mt, mt_ceil, mt_nat, mt_lb, mt_nat[1:],
        title="(b) 26.4B Search & Tool Agents (BC+ & τ²)",
        xlabel="Agent wall speedup vs. 4/4 (×)", ylabel="2-bench avg (%)",
        xlim=(0.88, 2.34), ylim=(33.0, 75.0),
        xticks=[1.0, 1.4, 1.8, 2.2], yticks=[40, 50, 60, 70],
        nat_offs={"4/4": (0, -11.0, "center"), "3/3": (0, -11.0, "center"),
                  "2/2": (-6, -11.0, "center"), "1/1": (-8, -1.5, "right")},
    )
    ax_mt.text(2.31, mt_ceil + 0.8, f"4/4: {mt_ceil:.1f}%",
               fontsize=6.8, color=c["nat"], fontweight="bold", ha="right", va="bottom")
    ax_mt.annotate("", xy=(mt_lb[1][0], mt_lb[1][1] - 1.1), xytext=(mt_nat[2][0], mt_nat[2][1] + 1.1),
                   arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax_mt.annotate("", xy=(mt_lb[2][0], mt_lb[2][1] - 1.3), xytext=(mt_nat[3][0], mt_nat[3][1] + 1.3),
                   arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax_mt.annotate(
        f"4/3 (r=0): {mt_lb[0][1]:.1f}%\n(≈4/4, {mt_lb[0][0]:.2f}×)",
        (mt_lb[0][0], mt_lb[0][1]), xytext=(-52, 16), textcoords="offset points",
        fontsize=6.6, color=c["ours"], fontweight="bold", ha="left", va="bottom", linespacing=1.08,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.88, pad=0.18),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )
    ax_mt.annotate(
        f"4/2 (r=0): {mt_lb[1][1]:.1f}%\n(+{mt_lb[1][1] - mt_nat[2][1]:.1f}, {mt_lb[1][0]:.2f}×)",
        (mt_lb[1][0], mt_lb[1][1]), xytext=(20, 20), textcoords="offset points",
        fontsize=6.6, color=c["ours"], fontweight="bold", ha="center", va="bottom", linespacing=1.1,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.88, pad=0.18),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )
    ax_mt.annotate(
        f"4/1 (r=128): {mt_lb[2][1]:.1f}%\n(+{mt_lb[2][1] - mt_nat[3][1]:.1f}, {mt_lb[2][0]:.2f}×)",
        (mt_lb[2][0], mt_lb[2][1]), xytext=(-38, -10), textcoords="offset points",
        fontsize=6.8, color=c["ours"], fontweight="bold", ha="right", va="top", linespacing=1.1,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.92, pad=0.20),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )

    # Panel (c): 26.4B Single-Turn
    st_ceil, st_nat, st_lb_43, st_lb = INKL["nat"][0][1], INKL["nat"], INKL["lb"][0], INKL["lb"][1:]
    _draw_pareto(
        ax_st, st_ceil, st_nat, st_lb, st_nat[2:],
        title="(c) 26.4B Single-Turn (3-Bench, 512K)",
        xlabel="128K decode speedup vs. 4/4 (×)", ylabel="3-bench avg (%)",
        xlim=(0.86, 2.98), ylim=(30.0, 91.5),
        xticks=[1.0, 1.5, 2.0, 2.5, 3.0], yticks=[40, 50, 60, 70, 80],
        nat_offs={"4/4": (0, 10.0, "center"), "3/3": (6, 8.5, "left"),
                  "2/2": (-4, -11.0, "center"), "1/1": (-8, -1.5, "right")},
    )
    ax_st.text(2.95, st_ceil + 1.5, f"4/4: {st_ceil:.1f}%",
               fontsize=6.8, color=c["nat"], fontweight="bold", ha="right", va="bottom")
    ax_st.scatter([st_lb_43[0]], [st_lb_43[1]], marker="s", s=48, facecolor=c["bg"],
                  edgecolor=c["ours"], lw=1.4, zorder=5)
    ax_st.annotate(
        f"4/3 (r=0)\n{st_lb_43[1]:.1f}%", (st_lb_43[0], st_lb_43[1]),
        xytext=(-16, -18), textcoords="offset points",
        fontsize=6.5, color=c["ours_dark"], fontweight="bold", ha="center", va="top", linespacing=1.08,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.88, pad=0.14),
        arrowprops=dict(arrowstyle="-", color=c["ours_dark"], lw=0.55, shrinkA=0, shrinkB=3.0), zorder=6,
    )
    ax_st.annotate("", xy=(st_lb[0][0], st_lb[0][1] - 1.9), xytext=(st_nat[2][0], st_nat[2][1] + 1.9),
                   arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax_st.annotate("", xy=(st_lb[1][0], st_lb[1][1] - 2.0), xytext=(st_nat[3][0], st_nat[3][1] + 2.0),
                   arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax_st.annotate(
        f"4/2 (r=128): {st_lb[0][1]:.1f}%\n(+{st_lb[0][1] - st_nat[2][1]:.1f}*, {st_lb[0][0]:.2f}×)",
        (st_lb[0][0], st_lb[0][1]), xytext=(18, 10), textcoords="offset points",
        fontsize=6.8, color=c["ours"], fontweight="bold", ha="left", va="center", linespacing=1.1,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.88, pad=0.20),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )
    ax_st.annotate(
        f"4/1 (r=128): {st_lb[1][1]:.1f}%\n(+{st_lb[1][1] - st_nat[3][1]:.1f}*, {st_lb[1][0]:.2f}×)",
        (st_lb[1][0], st_lb[1][1]), xytext=(-14, 24), textcoords="offset points",
        fontsize=6.8, color=c["ours"], fontweight="bold", ha="center", va="bottom", linespacing=1.1,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.90, pad=0.20),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )

    # Panel (d): 2.6B Dense Ouro
    _draw_pareto(
        ax_ou, ouro_ceil, ouro_nat, ouro_lb, ouro_nat[2:],
        title="(d) 2.6B Dense Ouro (11-Bench)",
        xlabel="E2E token speedup vs. 4/4 (×)", ylabel="11-bench avg (%)",
        xlim=(0.76, 4.55), ylim=(38.0, 82.0),
        xticks=[1.0, 2.0, 3.0, 4.0], yticks=[40, 50, 60, 70, 80],
        nat_offs={"4/4": (2, 10.0, "left"), "3/3": (3, 9.0, "left"),
                  "2/2": (-3, -11.0, "center"), "1/1": (-8, -1.5, "right")},
    )
    ax_ou.text(4.50, ouro_ceil + 1.4, f"4/4: {ouro_ceil:.1f}%",
               fontsize=6.8, color=c["nat"], fontweight="bold", ha="right", va="bottom")
    ax_ou.annotate("", xy=(ouro_lb[0][0], ouro_lb[0][1] - 1.4), xytext=(ouro_nat[2][0], ouro_nat[2][1] + 1.4),
                   arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax_ou.annotate("", xy=(ouro_lb[1][0], ouro_lb[1][1] - 1.6), xytext=(ouro_nat[3][0], ouro_nat[3][1] + 1.6),
                   arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax_ou.annotate(
        f"4/2 (r=16): {ouro_lb[0][1]:.1f}%\n(+{ouro_lb[0][1] - ouro_nat[2][1]:.1f}, {ouro_lb[0][0]:.2f}×)",
        (ouro_lb[0][0], ouro_lb[0][1]), xytext=(4, 15), textcoords="offset points",
        fontsize=6.8, color=c["ours"], fontweight="bold", ha="left", va="bottom", linespacing=1.1,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.88, pad=0.20),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )
    ax_ou.annotate(
        f"4/1 (r=16): {ouro_lb[1][1]:.1f}%\n(+{ouro_lb[1][1] - ouro_nat[3][1]:.1f}, {ouro_lb[1][0]:.2f}×)",
        (ouro_lb[1][0], ouro_lb[1][1]), xytext=(-18, 20), textcoords="offset points",
        fontsize=6.8, color=c["ours"], fontweight="bold", ha="center", va="bottom", linespacing=1.1,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.90, pad=0.20),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.6, shrinkA=0, shrinkB=3.0), zorder=6,
    )

    handles = [
        plt.Line2D([], [], color=c["nat_light"], ls="--", lw=1.55, marker="o", mfc=c["nat"], mec=c["bg"], ms=5.6, label="Original n/n (tied)"),
        plt.Line2D([], [], color=c["ours"], ls="-", lw=2.3, marker="s", mfc=c["ours"], mec=c["bg"], ms=5.8, label="LoopBridge 4/n (ours)"),
        plt.Line2D([], [], color="none", marker="s", mfc=c["dist"], mec=c["bg"], ms=6.0, label="Distilled 1/1 (35M tok)"),
        plt.Line2D([], [], color="none", marker="s", mfc=c["bg"], mec=c["ours"], mew=1.4, ms=5.8, label="4/3 (r=0) boundary"),
        plt.Line2D([], [], color=c["nat"], ls=":", lw=1.05, alpha=0.82, label="Original 4/4 ceiling"),
    ]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.005), ncol=5,
                     fontsize=7.3, handlelength=1.6, columnspacing=1.15, handletextpad=0.4, frameon=False)
    for t in leg.get_texts():
        t.set_color(c["ink"])

    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.10, wspace=0.22, hspace=0.38)
    out = OUT_DIR / c["out"]
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08, facecolor=c["bg"])
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    for t in ("light", "dark"):
        draw(t)
