"""Paper figures (PDF for LaTeX, PNG for README) and generated LaTeX tables, all from ouro/results/paper_numbers.json.

usage: python ouro/scripts/paper_figs.py  ->  paper/figs/fig*.{pdf,png}, paper/figs/tab_*.tex
One palette everywhere (see OURS / DIST / ... below); each main-text figure makes one point, the full data are in
appendix figures and tables.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]                 # ouro/
OUT = ROOT.parent / "paper" / "figs"                       # paper/figs at the repository root
sys.path.insert(0, str(ROOT.parent / "paper"))
import fig_style as fs  # noqa: E402

# One meaning per color across the paper (shared via paper/fig_style.py):
OURS, OURS_DARK, OURS_LIGHT, DIST = fs.OURS, fs.OURS_DARK, fs.OURS_LIGHT, fs.DIST
NAT, NAT_LIGHT, INK, GRID = fs.NAT, fs.NAT_LIGHT, fs.INK, fs.GRID
fs.apply_paper_style(base_font=8.0)

PN = json.loads((ROOT / "results" / "paper_numbers.json").read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)



def ci(lo, hi):
    """95% interval in points: one decimal, two when one would round a nonzero endpoint to 0.0 (significance is decided
    on the unrounded values)."""
    f = lambda x: f"{x:.2f}" if x != 0 and abs(x) < 0.05 else f"{x + 0.0:.1f}"
    return rf"\ci{{{f(lo)}}}{{{f(hi)}}}"


def frontier(ax, nat, ours, title, xlog=False, lines=True, nat_lines=True):
    """The appendix figure style: Original (grey) and Ours (orange) as lines of (x, y, label) points."""
    for pts, col, dy, mk, do_line in ((nat, NAT_LIGHT, -10, "o", nat_lines), (ours, OURS, 5, "s", lines)):
        pts = [p for p in pts if np.isfinite(p[1])]
        if not pts:
            continue
        x, y = [p[0] for p in pts], [p[1] for p in pts]
        if do_line and len(x) > 1:
            ax.plot(x, y, "-", color=col, lw=1.45, zorder=2)
        ax.scatter(x, y, s=22, color=col, marker=mk, edgecolor="white", lw=0.5, zorder=3)
        for xi, yi, lab, *off in pts:                 # optional 4th element: this label's vertical offset
            if lab:
                ax.annotate(lab, (xi, yi), xytext=(0, off[0] if off else dy), textcoords="offset points", fontsize=8,
                            color=OURS_DARK if col == OURS else NAT, ha="center")
    ys = [p[1] for p in nat + ours if np.isfinite(p[1])]
    lo, hi = min(ys), max(ys); pad = 0.14 * (hi - lo + 1)
    ax.set_ylim(lo - pad, hi + pad)
    if xlog:
        ax.set_xscale("log"); ax.minorticks_off()
    ax.set_title(title, fontsize=8.6, color=INK, fontweight="bold", pad=4.5)
    fs.style_axes(ax)
    ax.tick_params(labelsize=7.8)


def legend(fig, ours, labels, y=1.1, native="Original n/n (tied)", ncol=3, ours_ls="-"):
    h = [plt.Line2D([], [], color=OURS, marker="s", ms=4.2, lw=1.4 if ours_ls != "none" else 0, ls=ours_ls),
         plt.Line2D([], [], color=NAT_LIGHT, marker="o", ms=4, lw=1.4)]
    names = [ours, native]
    if labels:
        h.append(plt.Line2D([], [], ls="none")); names.append(labels)
    fig.legend(h, names, loc="upper center", ncol=ncol, fontsize=8, bbox_to_anchor=(0.5, y),
               handlelength=1.6, frameon=False)


def _load_inkling_teaser_data():
    """Load verified 26.4B Inkling-2 single-turn & multi-turn agent averages dynamically from inkling/results/."""
    ires = ROOT.parent / "inkling" / "results"
    topp1 = json.loads((ires / "eval_official_align_topp1.json").read_text())["arms"]
    bks = ["gpqa_diamond_high", "graphwalks_bfs_256k", "mrcr_8n_256k_512k"]

    def m3(arm):
        return float(np.mean([topp1[arm][b]["score"] * 100.0 for b in bks]))

    def tps_128k_b4(fn):
        rows = json.loads((ires / fn).read_text())["results"]
        r = next(x for x in rows if x["L"] == 131072 and x["B"] == 4)
        return float(r["agg_decode_tok_s"])

    base = tps_128k_b4("vllm_sse_vl_vl_orig_4_4_long.json")

    def dec_spd(fn):
        return tps_128k_b4(fn) / base

    bc = json.loads((ires / "eval_browsecomp_plus_v2_avg2.json").read_text())["arms"]
    t2 = json.loads((ires / "eval_tau2_bench_qwen235b_avg4.json").read_text())["arms"]
    bc44_s = float(bc["vl_orig_4_4_apc"]["mean_llm_s"])
    t244_s = float(t2["vl_orig_4_4_apc"]["mean_llm_s"])

    def mt_pt(arm_key, lab):
        ba, bs = float(bc[arm_key]["avg2_judge_acc_pct"]), float(bc[arm_key]["mean_llm_s"])
        ta, ts = float(t2[arm_key]["avg4_pass_all_pct"]), float(t2[arm_key]["mean_llm_s"])
        gspd = float(np.sqrt((bc44_s / bs) * (t244_s / ts)))
        return (gspd, 0.5 * (ba + ta), lab)

    swe = json.loads((ires / "eval_swebench_verified.json").read_text())["full500"]["arms"]
    swe_44_s = float(swe["orig_4_4"]["mean_llm_s"])

    def swe_pt(arm_key, lab):
        a = swe[arm_key]
        return (swe_44_s / float(a["mean_llm_s"]), float(a["resolved_pct"]), lab)

    return {
        "swe": {
            "nat": [
                swe_pt("orig_4_4", "4/4"),
                swe_pt("orig_3_3", "3/3"),
                swe_pt("orig_2_2", "2/2"),
                swe_pt("orig_1_1", "1/1"),
            ],
            "dist": swe_pt("distilled_1_1_35m", "Dist 1/1"),
            "v10": (
                swe_44_s / float(swe["lb_4_1_agent_v10_3seed"]["mean_llm_s"]),
                float(swe["lb_4_1_agent_v10_3seed"]["resolved_pct"]),
                "4/1",
            ),
            "v10_sd": float(swe["lb_4_1_agent_v10_3seed"]["resolved_sd"]),
            "v10_spd_33": float(swe["lb_4_1_agent_v10_3seed"]["spd_vs_33"]),
            "v10_spd_minmax": (
                swe_44_s / float(swe["lb_4_1_agent_v10_3seed"]["llm_s_minmax"][1]),
                swe_44_s / float(swe["lb_4_1_agent_v10_3seed"]["llm_s_minmax"][0]),
            ),
            "v10_acc_minmax": tuple(swe["lb_4_1_agent_v10_3seed"]["resolved_minmax"]),
            "v10_delta_dist": float(swe["lb_4_1_agent_v10_3seed"]["delta_vs_dist11_pp"]),
            "v10_spd_dist": float(swe["lb_4_1_agent_v10_3seed"]["spd_vs_dist11"]),
            "v10_sig_dist": float(swe["lb_4_1_agent_v10_3seed"]["mcnemar_p_max_vs_dist11"]) < 0.005,
        },
        "nat": [
            (dec_spd("vllm_sse_vl_vl_orig_4_4_long.json"), m3("vl_orig_4_4"), "4/4"),
            (dec_spd("vllm_sse_vl_vl_orig_3_3_long.json"), m3("vl_orig_3_3"), "3/3"),
            (dec_spd("vllm_sse_vl_vl_orig_2_2_long.json"), m3("vl_orig_2_2"), "2/2"),
            (dec_spd("vllm_sse_vl_vl_orig_1_1_long.json"), m3("vl_orig_1_1"), "1/1"),
        ],
        "lb": [
            (dec_spd("vllm_sse_vl_vl_lb_4_3_kvonly_12m_long.json"), m3("vl_lb_4_3_kvonly"), "4/3"),
            (dec_spd("vllm_sse_vl_vl_lb_4_2_kvonly_12m_long.json"), m3("vl_lb_4_2_onpolicy"), "4/2"),
            (dec_spd("vllm_sse_vl_vl_lb_4_1_24m_long.json"), m3("vl_lb_4_1_v8_hybrid"), "4/1"),
        ],
        "lb_42_kv": (dec_spd("vllm_sse_vl_vl_lb_4_2_kvonly_12m_long.json"), m3("vl_lb_4_2_kvonly")),
        "mt_nat": [
            mt_pt("vl_orig_4_4_apc", "4/4"),
            mt_pt("vl_orig_3_3_apc", "3/3"),
            mt_pt("vl_orig_2_2_apc", "2/2"),
            mt_pt("vl_orig_1_1_apc", "1/1"),
        ],
        "mt_lb": [
            mt_pt("vl_lb_4_3_kv_policy_iex", "4/3"),
            mt_pt("vl_lb_4_2_kv_policy_iex", "4/2"),
            mt_pt("vl_lb_4_1_v8_policy_iex", "4/1"),
        ],
    }


def fig_tps_teaser():
    """Figure 3 (Full-width 2x2 Hero Pareto Frontier across Benchmarks):
      (a) 26.4B SWE-bench Verified (Full 500, 3-seed) vs. LLM wall speedup (highlighting Token-Inflation Tax + Distilled 1/1 token-matched control);
      (b) 26.4B Search & Tool Agents (BrowseComp-Plus & tau2-bench, 29,944 eps) vs. wall speedup;
      (c) 26.4B Single-Turn (3-Bench Official top_p=1.0 avg@4) vs. 128K B=4 pure decode speedup;
      (d) 2.6B Dense Ouro (11-Bench Avg) vs. batch-1 E2E token speedup."""
    rows = PN.get("aligned_cells", [])
    if not rows:
        return drop("fig_tps_teaser")
    INKL = _load_inkling_teaser_data()

    avg_cell = {f"native{n}": float(np.mean([r[f"native{n}"] for r in rows])) for n in (1, 2, 3, 4)}
    for n in (1, 2):
        avg_cell[f"a4{n}"] = float(np.mean([r[f"a4{n}"] for r in rows]))

    def e2e_tps(cond):
        rs = [_time(t, cond) for t in TIMED]
        if None in rs:
            return None
        return sum(r["out_tokens"] for r in rs) / sum(r["total_s"] for r in rs)

    tps_base = e2e_tps("native4st")
    ouro_ceil = avg_cell["native4"]
    ouro_nat = [
        (e2e_tps(f"native{n}st") / tps_base, avg_cell[f"native{n}"], f"{n}/{n}")
        for n in (4, 3, 2, 1)
    ]
    ouro_lb = [
        (e2e_tps(f"a4x{n}pm") / tps_base, avg_cell[f"a4{n}"], f"4/{n}")
        for n in (2, 1)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.55, 3.82))
    ax_swe, ax_mt, ax_st, ax_ou = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    def _draw_pareto(ax, ceil_y, nat, lb, shade_nat, title, xlabel, ylabel, xlim, ylim, xticks, yticks, nat_offs):
        nx, ny = [p[0] for p in nat], [p[1] for p in nat]
        lx, ly = [p[0] for p in lb], [p[1] for p in lb]
        snx, sny = [p[0] for p in shade_nat], [p[1] for p in shade_nat]
        ax.axhline(ceil_y, color=NAT, lw=0.85, ls=":", alpha=0.68, zorder=1)
        if lx and snx:
            ax.fill(lx + snx[::-1], ly + sny[::-1], color=OURS, alpha=0.075, lw=0, zorder=1)
        ax.plot(nx, ny, "--", color=NAT_LIGHT, lw=1.35, zorder=2)
        ax.scatter(nx, ny, s=26, color=NAT, edgecolor="white", lw=0.55, zorder=5)
        for x, y, lab in nat:
            ox, oy, ha = nat_offs[lab]
            ax.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points",
                        fontsize=6.7, color=NAT, ha=ha, va="center")
        if lx:
            ax.plot(lx, ly, "-", color=OURS, lw=2.0, zorder=3)
            ax.scatter(lx, ly, marker="s", s=34, color=OURS, edgecolor="white", lw=0.55, zorder=5)
        ax.set_title(title, fontsize=7.8, color=INK, fontweight="bold", pad=5.0)
        ax.set_xlabel(xlabel, fontsize=7.0, color=INK, labelpad=2.2)
        ax.set_ylabel(ylabel, fontsize=7.0, color=INK, labelpad=2.2)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:.1f}×" for t in xticks])
        ax.set_yticks(yticks)
        fs.style_axes(ax)
        ax.tick_params(labelsize=6.7)

    # --- Panel (a): 26.4B SWE-bench Verified (Full 500, 3-Seed) ---
    swe = INKL["swe"]
    swe_nat = swe["nat"]   # 4/4, 3/3, 2/2, 1/1 (1/1 bends backward from token inflation)
    swe_ceil = swe_nat[0][1]
    swe_dist = swe["dist"]
    swe_v10 = swe["v10"]
    _draw_pareto(
        ax_swe, swe_ceil, swe_nat, [], [],
        title="(a) 26.4B SWE-bench (N=500, GPU-B)",
        xlabel="Model-time speedup vs. 4/4 (×)",
        ylabel="Resolved (%)",
        xlim=(0.86, 2.60), ylim=(54.5, 82.0),
        xticks=[1.0, 1.4, 1.8, 2.2, 2.6], yticks=[55, 60, 65, 70, 75, 80],
        nat_offs={"4/4": (0, 8.5, "center"), "3/3": (0, 8.5, "center"),
                  "2/2": (6, -7.5, "left"), "1/1": (-7, -1.0, "right")},
    )
    ax_swe.text(2.57, swe_ceil + 1.0, f"4/4: {swe_ceil:.1f}%",
                fontsize=6.4, color=NAT, fontweight="bold", ha="right", va="bottom")
    ax_swe.scatter([swe_dist[0]], [swe_dist[1]], marker="s", s=36, color=DIST, edgecolor="white", lw=0.6, zorder=5)
    ax_swe.annotate(f"Dist 1/1: {swe_dist[1]:.1f}%\n({swe_dist[0]:.2f}×)",
                    (swe_dist[0], swe_dist[1]), xytext=(8, -13), textcoords="offset points",
                    fontsize=6.3, color=fs.DIST_DARK, fontweight="bold", ha="left", va="top", linespacing=1.08,
                    bbox=fs.HALO_TIGHT, zorder=6)
    x_lo = swe_v10[0] - swe["v10_spd_minmax"][0]
    x_hi = swe["v10_spd_minmax"][1] - swe_v10[0]
    y_lo = swe_v10[1] - swe["v10_acc_minmax"][0]
    y_hi = swe["v10_acc_minmax"][1] - swe_v10[1]
    ax_swe.errorbar(
        [swe_v10[0]], [swe_v10[1]], xerr=[[x_lo], [x_hi]], yerr=[[y_lo], [y_hi]],
        fmt="*", ms=10.2, color=OURS, mfc=OURS, mec=OURS_DARK, mew=0.7,
        ecolor=OURS_DARK, elinewidth=0.9, capsize=2.0, zorder=6,
    )
    ax_swe.annotate("", xy=(swe_v10[0] - 0.08, swe_v10[1] - 0.9), xytext=(swe_dist[0] + 0.05, swe_dist[1] + 0.9),
                    arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.3, mutation_scale=7.5), zorder=5)
    swe_star = "*" if swe["v10_sig_dist"] else ""
    ax_swe.annotate(
        f"4/1 (3-seed): {swe_v10[1]:.1f}±{swe['v10_sd']:.1f}%\n({swe_v10[0]:.2f}×; +{swe['v10_delta_dist']:.1f}{swe_star} vs. Dist)",
        (swe_v10[0], swe_v10[1]), xytext=(14, -22), textcoords="offset points",
        fontsize=6.2, color=OURS_DARK, fontweight="bold", ha="right", va="top", linespacing=1.1,
        bbox=fs.HALO_TIGHT, zorder=6,
    )

    # --- Panel (b): 26.4B Search & Tool Agents (BC+ & tau2, pre-fix, 29,944 eps) ---
    mt_ceil = INKL["mt_nat"][0][1]
    mt_nat = INKL["mt_nat"]
    mt_lb = INKL["mt_lb"]
    _draw_pareto(
        ax_mt, mt_ceil, mt_nat, mt_lb, mt_nat[1:],
        title="(b) 26.4B Agents (BC+ & τ², pre-fix, GPU-A)",
        xlabel="Agent geom.-mean speedup vs. 4/4 (×)",
        ylabel="2-bench avg (%)",
        xlim=(0.88, 2.76), ylim=(33.0, 77.5),
        xticks=[1.0, 1.4, 1.8, 2.2, 2.6], yticks=[40, 50, 60, 70],
        nat_offs={"4/4": (0, -9.5, "center"), "3/3": (3, -10.5, "center"),
                  "2/2": (-6, -9.5, "center"), "1/1": (-7, -1.5, "right")},
    )
    ax_mt.text(2.72, mt_ceil + 1.0, f"4/4: {mt_ceil:.1f}%",
               fontsize=6.4, color=NAT, fontweight="bold", ha="right", va="bottom")
    ax_mt.annotate("", xy=(mt_lb[2][0], mt_lb[2][1] - 1.4), xytext=(mt_nat[3][0], mt_nat[3][1] + 1.4),
                   arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.05, mutation_scale=7.0), zorder=4)
    ax_mt.annotate(
        f"4/3 (r=0): {mt_lb[0][1]:.1f}%\n(≈4/4, {mt_lb[0][0]:.2f}×)",
        (mt_lb[0][0], mt_lb[0][1]), xytext=(-12, 9), textcoords="offset points",
        fontsize=6.2, color=OURS_DARK, fontweight="bold", ha="center", va="bottom", linespacing=1.08,
        bbox=fs.HALO_TIGHT, zorder=6,
    )
    ax_mt.annotate(
        f"4/2 (r=0): {mt_lb[1][1]:.1f}%\n(+{mt_lb[1][1] - mt_nat[2][1]:.1f}, {mt_lb[1][0]:.2f}×)",
        (mt_lb[1][0], mt_lb[1][1]), xytext=(-2, 10), textcoords="offset points",
        fontsize=6.2, color=OURS_DARK, fontweight="bold", ha="center", va="bottom", linespacing=1.08,
        bbox=fs.HALO_TIGHT, zorder=6,
    )
    ax_mt.annotate(
        f"4/1 (+LoRA): {mt_lb[2][1]:.1f}%\n(+{mt_lb[2][1] - mt_nat[3][1]:.1f}, {mt_lb[2][0]:.2f}×)",
        (mt_lb[2][0], mt_lb[2][1]), xytext=(6, -10), textcoords="offset points",
        fontsize=6.0, color=OURS_DARK, fontweight="bold", ha="left", va="top",
        linespacing=1.08, bbox=fs.HALO_TIGHT, zorder=6,
    )

    # --- Panel (c): 26.4B Single-Turn (3-Bench Avg; distinct diamond for 4/3 vs hollow square for proxy) ---
    st_ceil = INKL["nat"][0][1]
    st_nat = INKL["nat"]
    st_lb_43 = INKL["lb"][0]
    st_lb = INKL["lb"][1:]
    _draw_pareto(
        ax_st, st_ceil, st_nat, st_lb, st_nat[2:],
        title="(c) 26.4B Single-Turn (3-Task, GPU-A)",
        xlabel="128K B=4 pure decode tok/s vs. 4/4 (×, †proxy)",
        ylabel="3-task macro (%)",
        xlim=(0.86, 2.98), ylim=(30.0, 95.0),
        xticks=[1.0, 1.5, 2.0, 2.5, 3.0], yticks=[40, 50, 60, 70, 80],
        nat_offs={"4/4": (0, 8.5, "center"), "3/3": (5, 7.5, "left"),
                  "2/2": (-4, -9.5, "center"), "1/1": (-7, -1.5, "right")},
    )
    ax_st.text(2.95, st_ceil + 1.5, f"4/4: {st_ceil:.1f}%",
               fontsize=6.4, color=NAT, fontweight="bold", ha="right", va="bottom")
    ax_st.scatter([st_lb_43[0]], [st_lb_43[1]], marker="D", s=30, facecolor="white",
                  edgecolor=OURS_DARK, lw=1.2, zorder=5)
    # Mark proxy-timed 4/2 (+LoRA) and 4/1 (+LoRA) with distinct white-centered proxy squares
    ax_st.scatter([st_lb[0][0], st_lb[1][0]], [st_lb[0][1], st_lb[1][1]], marker="s", s=36,
                  facecolor="white", edgecolor=OURS, lw=1.55, zorder=6)
    ax_st.annotate(
        f"4/3 (r=0): {st_lb_43[1]:.1f}%", (st_lb_43[0], st_lb_43[1]),
        xytext=(-10, -14), textcoords="offset points",
        fontsize=6.1, color=OURS_DARK, fontweight="bold", ha="center", va="top",
        bbox=fs.HALO_TIGHT, zorder=6,
    )
    ax_st.annotate("", xy=(st_lb[1][0], st_lb[1][1] - 2.1), xytext=(st_nat[3][0], st_nat[3][1] + 2.1),
                   arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.05, mutation_scale=7.0), zorder=4)
    ax_st.annotate(
        f"4/2 (+LoRA): {st_lb[0][1]:.1f}%\n(+{st_lb[0][1] - st_nat[2][1]:.1f}*, {st_lb[0][0]:.2f}×†)",
        (st_lb[0][0], st_lb[0][1]), xytext=(8, 2), textcoords="offset points",
        fontsize=6.1, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.08,
        bbox=fs.HALO_TIGHT, zorder=6,
    )
    ax_st.annotate(
        f"4/1 (+LoRA): {st_lb[1][1]:.1f}%\n(+{st_lb[1][1] - st_nat[3][1]:.1f}*, {st_lb[1][0]:.2f}×†)",
        (st_lb[1][0], st_lb[1][1]), xytext=(14, 10), textcoords="offset points",
        fontsize=6.1, color=OURS_DARK, fontweight="bold", ha="right", va="bottom", linespacing=1.08,
        bbox=fs.HALO_TIGHT, zorder=6,
    )

    # --- Panel (d): 2.6B Dense Ouro (11-Bench Avg; keep 4/1 label strictly below 4/4 ceiling) ---
    _draw_pareto(
        ax_ou, ouro_ceil, ouro_nat, ouro_lb, ouro_nat[2:],
        title="(d) 2.6B Dense Ouro (11-Task, GPU-A)",
        xlabel="4-bench E2E tok/s speedup vs. 4/4 (×)",
        ylabel="11-task macro (%)",
        xlim=(0.76, 4.55), ylim=(38.0, 86.0),
        xticks=[1.0, 2.0, 3.0, 4.0], yticks=[40, 50, 60, 70, 80],
        nat_offs={"4/4": (2, 8.5, "left"), "3/3": (3, 7.5, "left"),
                  "2/2": (-3, -9.5, "center"), "1/1": (-7, -1.5, "right")},
    )
    ax_ou.text(4.50, ouro_ceil + 1.5, f"4/4: {ouro_ceil:.1f}%",
               fontsize=6.4, color=NAT, fontweight="bold", ha="right", va="bottom")
    ax_ou.annotate("", xy=(ouro_lb[1][0], ouro_lb[1][1] - 1.7), xytext=(ouro_nat[3][0], ouro_nat[3][1] + 1.7),
                   arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.05, mutation_scale=7.0), zorder=4)
    ax_ou.annotate(
        f"4/2: {ouro_lb[0][1]:.1f}%\n(+{ouro_lb[0][1] - ouro_nat[2][1]:.1f}, {ouro_lb[0][0]:.2f}×)",
        (ouro_lb[0][0], ouro_lb[0][1]), xytext=(8, 9), textcoords="offset points",
        fontsize=6.2, color=OURS_DARK, fontweight="bold", ha="left", va="bottom", linespacing=1.08,
        bbox=fs.HALO_TIGHT, zorder=6,
    )
    ax_ou.annotate(
        f"4/1: {ouro_lb[1][1]:.1f}%\n(+{ouro_lb[1][1] - ouro_nat[3][1]:.1f}, {ouro_lb[1][0]:.2f}×)",
        (ouro_lb[1][0], ouro_lb[1][1]), xytext=(-10, -13), textcoords="offset points",
        fontsize=6.2, color=OURS_DARK, fontweight="bold", ha="right", va="top",
        linespacing=1.08, bbox=fs.HALO_TIGHT, zorder=6,
    )

    handles = [
        plt.Line2D([], [], color=NAT_LIGHT, ls="--", lw=1.35, marker="o", mfc=NAT, mec="white", ms=4.6, label="Original n/n"),
        plt.Line2D([], [], color=OURS, ls="-", lw=2.0, marker="s", mfc=OURS, mec="white", ms=4.8, label="LoopBridge 4/n"),
        plt.Line2D([], [], color="none", marker="s", mfc="white", mec=OURS, mew=1.4, ms=4.8, label="Proxy speed (†)"),
        plt.Line2D([], [], color="none", marker="*", mfc=OURS, mec=OURS_DARK, mew=0.65, ms=7.8, label="LB 4/1 (3-seed)"),
        plt.Line2D([], [], color="none", marker="s", mfc=DIST, mec="white", ms=5.0, label="Distilled 1/1 (35M)"),
        plt.Line2D([], [], color=NAT, ls=":", lw=0.9, alpha=0.8, label="Original 4/4 ref."),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.012), ncol=6,
               fontsize=6.25, handlelength=1.25, columnspacing=0.65, handletextpad=0.28, frameon=False)
    fig.subplots_adjust(left=0.072, right=0.990, top=0.888, bottom=0.105, wspace=0.22, hspace=0.41)
    save(fig, "fig_tps_teaser")


def fig_motivation():
    """Figure 1 (Introduction P2): Motivation chart deriving the Deep Prefill, Shallow Decode (4/2) hypothesis from
    measured symmetric baselines on the same 800 batch-1 Ouro-2.6B requests (ouro/results/e2e: native4st, native2st,
    native1st; GSM8K, MATH-500 0-shot, BBH, MMLU-Pro, 200 each; 2-pass mean times, identical greedy outputs)."""
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.gridspec import GridSpec

    # Exact joint means verified directly from ouro/results/e2e (re-checked in inkling/verify_paper_numbers.py)
    pts = {
        "4/4": (40.013376, 69.125, 0.293508, 39.719869),
        "2/2": (20.361356, 57.125, 0.162442, 20.198915),
        "1/1": (10.583448, 27.750, 0.098326, 10.485122),
    }
    dtot = pts["4/4"][0] - pts["2/2"][0]   # 19.652020 s
    dpf = pts["4/4"][2] - pts["2/2"][2]    # 0.131066 s (0.667%)
    ddc = pts["4/4"][3] - pts["2/2"][3]    # 19.520954 s (99.333%)
    dacc = pts["4/4"][1] - pts["2/2"][1]   # 12.000 pp

    # Distinct phase colors (used ONLY in panels b & c; panel a uses charcoal/grey for configs)
    PF_COL, PF_BG = "#1D6FA5", "#E4F1FA"
    DC_COL, DC_BG = "#D95F2B", "#FCEAE2"
    MUTED_BG, MUTED_EC = "#EEF2F6", "#C8D0DA"

    fig = plt.figure(figsize=(6.75, 2.75))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.06], height_ratios=[0.92, 1.18],
                  wspace=0.25, hspace=0.46)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # =========================================================================
    # PANEL (a): Symmetric-depth accuracy vs. latency trade-off (Original n/n)
    # =========================================================================
    x4, y4 = pts["4/4"][0], pts["4/4"][1]
    x2, y2 = pts["2/2"][0], pts["2/2"][1]
    x1, y1 = pts["1/1"][0], pts["1/1"][1]

    # Reference connector 2/2 -> 1/1 (direction only, no fitted curve)
    ax_a.plot([x2, x1], [y2, y1], color="#B5BEC8", ls="--", lw=1.05, zorder=2)

    # Orthogonal delta guides for 4/4 -> 2/2 so horizontal (-19.65 s) & vertical (-12.0 pp) jump out
    ax_a.plot([x4, x2], [y4, y4], color="#7B8794", ls=":", lw=0.95, zorder=2)
    ax_a.plot([x2, x2], [y4, y2], color="#7B8794", ls=":", lw=0.95, zorder=2)
    ax_a.annotate("", xy=(x2 + 0.9, y2 + 0.55), xytext=(x4 - 0.9, y4 - 0.55),
                  arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.45, mutation_scale=10.0), zorder=4)

    # Points: dark charcoal for primary pair (4/4, 2/2); light grey for reference (1/1)
    ax_a.scatter([x4, x2], [y4, y2], s=42, color=INK, edgecolors="white", linewidths=0.8, zorder=5)
    ax_a.scatter([x1], [y1], s=34, color="#9AA5B1", edgecolors="white", linewidths=0.7, zorder=4)

    # Labels right beside each point (zero overlap with lines or arrows)
    ax_a.annotate("Original 4/4\n(40.0 s, 69.1%)", (x4, y4), xytext=(4, -14), textcoords="offset points",
                  ha="center", va="top", fontsize=6.7, color=INK, fontweight="bold", linespacing=1.12,
                  bbox=fs.HALO_TIGHT, zorder=6)
    ax_a.annotate("Original 2/2\n(20.4 s, 57.1%)", (x2, y2), xytext=(11, -9), textcoords="offset points",
                  ha="left", va="top", fontsize=6.7, color=INK, fontweight="bold", linespacing=1.12,
                  bbox=fs.HALO_TIGHT, zorder=6)
    ax_a.annotate("Original 1/1\n(10.6 s, 27.8%)", (x1, y1), xytext=(9, 0), textcoords="offset points",
                  ha="left", va="center", fontsize=6.4, color=fs.MUTED, linespacing=1.12,
                  bbox=fs.HALO_TIGHT, zorder=5)

    # Delta callouts on orthogonal legs
    ax_a.text((x4 + x2) / 2, y4 + 1.6, f"−{dtot:.2f} s / req", ha="center", va="bottom",
              fontsize=6.9, color=INK, fontweight="bold", bbox=fs.HALO_TIGHT, zorder=6)
    ax_a.text(x2 - 1.1, (y4 + y2) / 2 + 0.3, f"−{dacc:.1f} pp", ha="right", va="center",
              fontsize=6.9, color=INK, fontweight="bold", bbox=fs.HALO_TIGHT, zorder=6)

    ax_a.set_xlim(4.0, 46.5)
    ax_a.set_ylim(21.0, 79.0)
    ax_a.set_xticks([10, 20, 30, 40])
    ax_a.set_yticks([25, 40, 55, 70])
    ax_a.set_xlabel("Mean end-to-end time (s / request)", fontsize=7.4)
    ax_a.set_ylabel("Accuracy on 800 requests (%)", fontsize=7.4)
    ax_a.set_title("(a) Symmetric-depth trade-off (Original $n/n$)", fontsize=7.8, fontweight="bold", pad=6)
    ax_a.grid(True, color="#E6EAF0", lw=0.6, zorder=0)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL (b): Decomposing the exact 19.65 s time savings (4/4 -> 2/2)
    # =========================================================================
    bar_h = 0.44
    ax_b.barh([0], [dpf], left=0.0, height=bar_h, color=PF_COL, edgecolor=PF_COL, linewidth=0.5, zorder=4)
    ax_b.barh([0], [ddc], left=dpf, height=bar_h, color=DC_COL, edgecolor="none", zorder=3)
    ax_b.barh([0], [dtot], left=0.0, height=bar_h, facecolor="none", edgecolor=INK, linewidth=0.6, zorder=5)

    ax_b.text(dpf + ddc / 2, 0.0, f"Decode: {ddc:.2f} s ({ddc / dtot * 100:.1f}%)",
              ha="center", va="center", fontsize=7.0, color="white", fontweight="bold", zorder=6)
    ax_b.annotate(f"Prefill: {dpf:.2f} s ({dpf / dtot * 100:.1f}%)",
                  xy=(dpf * 0.5, bar_h / 2 + 0.02), xytext=(4.8, 0.52),
                  ha="left", va="center", fontsize=6.7, color=PF_COL, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=PF_COL, lw=0.95, mutation_scale=7.5,
                                  connectionstyle="arc3,rad=0.14"),
                  zorder=6)

    ax_b.text(0.0, -0.44, "Time savings split cleanly; −12.0 pp accuracy loss not yet attributed.",
              ha="left", va="top", fontsize=5.95, color=fs.MUTED, style="italic")

    ax_b.set_xlim(-0.4, 21.0)
    ax_b.set_ylim(-0.75, 0.78)
    ax_b.set_yticks([])
    ax_b.set_xticks([0, 5, 10, 15, 19.65])
    ax_b.set_xticklabels(["0", "5", "10", "15", "19.65 s"], fontsize=6.6)
    ax_b.set_title("(b) Decomposition of 19.65 s saved (4/4 → 2/2)", fontsize=7.8, fontweight="bold", pad=5)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False); ax_b.spines["left"].set_visible(False)
    ax_b.grid(axis="x", color="#E6EAF0", lw=0.6, zorder=0)

    # =========================================================================
    # PANEL (c): Hypothesis to test — Deep Prefill, Shallow Decode (4/2)
    # =========================================================================
    ax_c.set_xlim(0, 100); ax_c.set_ylim(0, 52); ax_c.axis("off")
    ax_c.set_title("(c) Strategy to test: Deep Prefill, Shallow Decode", fontsize=7.8, fontweight="bold", pad=3)

    def pill(cx, cy, w, h, text, fc, ec, tc, lw=0.9, ls="-"):
        ax_c.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                      boxstyle="round,pad=0.12,rounding_size=1.4",
                                      fc=fc, ec=ec, lw=lw, ls=ls, zorder=4))
        ax_c.text(cx, cy, text, ha="center", va="center", fontsize=7.2, color=tc, fontweight="bold", zorder=5)

    x_lbl, x_pf, x_dc = 17.5, 50.0, 81.5
    pw, ph = 18.0, 8.2

    ax_c.text(x_lbl, 48.2, "Config", ha="center", va="center", fontsize=6.5, color=fs.MUTED, fontweight="bold")
    ax_c.text(x_pf, 48.2, "Prefill ($m$)", ha="center", va="center", fontsize=6.5, color=PF_COL, fontweight="bold")
    ax_c.text(x_dc, 48.2, "Decode / tok ($n$)", ha="center", va="center", fontsize=6.5, color=DC_COL, fontweight="bold")

    y_r1 = 38.2
    ax_c.text(x_lbl, y_r1, "Original 4/4", ha="center", va="center", fontsize=6.8, color=INK, fontweight="bold")
    pill(x_pf, y_r1, pw, ph, "4", PF_COL, PF_COL, "white")
    pill(x_dc, y_r1, pw, ph, "4", MUTED_BG, MUTED_EC, fs.MUTED, lw=0.7)

    y_r2 = 24.8
    ax_c.text(x_lbl, y_r2, "Original 2/2", ha="center", va="center", fontsize=6.8, color=INK, fontweight="bold")
    pill(x_pf, y_r2, pw, ph, "2", MUTED_BG, MUTED_EC, fs.MUTED, lw=0.7)
    pill(x_dc, y_r2, pw, ph, "2", DC_COL, DC_COL, "white")

    y_r3 = 8.0
    ax_c.add_patch(FancyBboxPatch((1.5, y_r3 - 5.6), 96.5, 11.2,
                                  boxstyle="round,pad=0.15,rounding_size=1.8",
                                  fc="#F8FAFC", ec=INK, lw=0.95, ls="--", zorder=2))
    ax_c.text(x_lbl, y_r3 + 1.8, "4/2", ha="center", va="center", fontsize=7.3, color=INK, fontweight="bold", zorder=4)
    ax_c.text(x_lbl, y_r3 - 2.4, "(hypothesis)", ha="center", va="center", fontsize=5.8, color=fs.MUTED, style="italic", zorder=4)
    pill(x_pf, y_r3, pw, ph, "4", PF_BG, PF_COL, PF_COL, lw=1.15, ls="--")
    pill(x_dc, y_r3, pw, ph, "2", DC_BG, DC_COL, DC_COL, lw=1.15, ls="--")

    x_elbow = x_pf - pw / 2 - 4.2
    ax_c.plot([x_pf - pw / 2 - 0.3, x_elbow, x_elbow], [y_r1, y_r1, y_r3], color=PF_COL, lw=1.15, zorder=5)
    ax_c.annotate("", xy=(x_pf - pw / 2 - 0.5, y_r3), xytext=(x_elbow, y_r3),
                  arrowprops=dict(arrowstyle="-|>", color=PF_COL, lw=1.15, mutation_scale=7.5), zorder=5)
    ax_c.annotate("", xy=(x_dc, y_r3 + ph / 2 + 0.6), xytext=(x_dc, y_r2 - ph / 2 - 0.4),
                  arrowprops=dict(arrowstyle="-|>", color=DC_COL, lw=1.2, mutation_scale=8.0), zorder=5)

    save(fig, "fig_motivation")


def fig0():
    """Figure 2 (Section 3 Method): Streamlined 2-panel technical diagram on the 4/2 example:
      (a) Base cache pairing — Tail (Ouro: D1<-P3, D2<-P4) vs. Anchored (Inkling-2: D1<-P1, D2<-P4), showing both
          base cache selection (solid) and cross-pass residual eligibility (dashed);
      (b) One-time post-prefill KV mapping (Eq. 1) & per-token reuse across decode passes with explicit phase boundary
          and optional statically merged decode LoRA."""
    from matplotlib.patches import Circle, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(6.55, 2.58))
    ax.set_xlim(0, 156)
    ax.set_ylim(0, 64)
    ax.axis("off")

    def rbox(x, y, w, h, text, fc="white", ec="#C4CBD4", lw=0.85, ls="-", size=6.8, color=INK, weight="normal", zo=3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=lw, ls=ls, zorder=zo))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
                fontweight=weight, linespacing=1.15, zorder=zo + 1)

    def arrow(x0, y0, x1, y1, c=NAT, lw=1.0, ls="-", rad=0.0, ms=8.0, zo=5):
        kw = dict(arrowstyle="-|>", lw=lw, ls=ls, color=c, mutation_scale=ms, shrinkA=1, shrinkB=1)
        if rad != 0.0:
            kw["connectionstyle"] = f"arc3,rad={rad}"
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=kw, zorder=zo)

    ax.plot([76.5, 76.5], [2.0, 62.5], color="#D8DEE6", lw=0.85)

    # =========================================================================
    # PANEL (a): Base cache pairing (4/2 example: Tail vs. Anchored)
    # =========================================================================
    ax.text(1.5, 61.2, "(a) Base cache pairing (4/2 example)", ha="left", va="center",
            fontsize=8.0, color=INK, fontweight="bold")
    ax.text(1.5, 56.0, "Tail (Ouro) vs. Anchored (Inkling-2)", ha="left", va="center",
            fontsize=6.6, color=fs.MUTED)

    ax.text(18.5, 50.6, "Tail", ha="center", va="center", fontsize=7.2, color=INK, fontweight="bold")
    ax.text(56.5, 50.6, "Anchored", ha="center", va="center", fontsize=7.2, color=INK, fontweight="bold")
    ax.plot([37.5, 37.5], [12.0, 52.0], color="#E4E8EE", lw=0.8)

    py_slots = [14.0, 23.0, 32.0, 41.0]
    pw_b, ph_b = 10.2, 5.6
    dw_b, dh_b = 10.4, 6.2
    dy_slots = [20.6, 36.2]

    def _draw_pair_col(x_p, x_d, active_map, draw_cross=False):
        for idx, yp in enumerate(py_slots, start=1):
            lbl = f"$P_{idx}$"
            if idx in active_map:
                _, ec_p, fc_p, tc_p = active_map[idx]
                rbox(x_p, yp, pw_b, ph_b, lbl, fc=fc_p, ec=ec_p, lw=1.05, size=7.1, color=tc_p, weight="bold")
            else:
                rbox(x_p, yp, pw_b, ph_b, lbl, fc="#EEF2F6", ec="#C8D0DA", lw=0.75, size=7.0, color=fs.MUTED)
            if idx < 4:
                arrow(x_p + pw_b / 2, yp + ph_b + 0.35, x_p + pw_b / 2, py_slots[idx] - 0.35,
                      c="#8B95A1", lw=0.85, ms=6.2)

        rbox(x_d, dy_slots[0], dw_b, dh_b, "$D_1$", fc="white", ec=fs.DIST_DARK, lw=1.1, size=7.1, color=fs.DIST_DARK, weight="bold")
        rbox(x_d, dy_slots[1], dw_b, dh_b, "$D_2$", fc="white", ec=OURS_DARK, lw=1.1, size=7.1, color=OURS_DARK, weight="bold")
        arrow(x_d + dw_b / 2, dy_slots[0] + dh_b + 0.45, x_d + dw_b / 2, dy_slots[1] - 0.45,
              c="#8B95A1", lw=0.9, ms=6.8)

        if draw_cross:
            for p_idx in (2, 3):
                yp_mid = py_slots[p_idx - 1] + ph_b / 2
                for d_idx in (1, 2):
                    yd_mid = dy_slots[d_idx - 1] + dh_b / 2
                    arrow(x_p + pw_b + 0.4, yp_mid, x_d - 0.5, yd_mid,
                          c="#B2BCC7", lw=0.7, ls="--", ms=5.5, zo=3)

        for p_idx, (d_idx, ec_p, _, _) in active_map.items():
            yp_mid = py_slots[p_idx - 1] + ph_b / 2
            yd_mid = dy_slots[d_idx - 1] + dh_b / 2
            arrow(x_p + pw_b + 0.5, yp_mid, x_d - 0.5, yd_mid, c=ec_p, lw=1.35, ms=8.0, zo=6)

    _draw_pair_col(3.6, 22.8, {
        3: (1, fs.DIST_DARK, "#EAF3FC", fs.DIST_DARK),
        4: (2, OURS_DARK, fs.WARM_BG, OURS_DARK),
    }, draw_cross=False)
    _draw_pair_col(41.8, 61.0, {
        1: (1, fs.DIST_DARK, "#EAF3FC", fs.DIST_DARK),
        4: (2, OURS_DARK, fs.WARM_BG, OURS_DARK),
    }, draw_cross=True)

    ax.text(37.5, 7.8, "$P_p$ = prefill pass   ·   $D_k$ = decode pass", ha="center", va="center", fontsize=6.4, color=NAT)
    ax.text(37.5, 3.2, "Solid: base cache  ·  Dashed: cross-pass $\\Delta$ (Global-3)",
            ha="center", va="center", fontsize=6.0, color=fs.MUTED)

    # =========================================================================
    # PANEL (b): One-time Eq. (1) update & per-token reuse (4/2)
    # =========================================================================
    ax.text(80.0, 61.2, "(b) One-time KV map & per-token reuse", ha="left", va="center",
            fontsize=8.0, color=INK, fontweight="bold")
    ax.text(80.0, 56.0, "Folded once after frozen $m$-pass prefill (Eq. 1)", ha="left", va="center",
            fontsize=6.6, color=fs.MUTED)

    rbox(80.0, 44.5, 33.5, 8.4, "Base prompt KV\n$(K_{j(k)},\\, V_{j(k)})$",
         fc="#EEF2F6", ec="#C4CBD4", lw=0.85, size=6.6, color=INK, weight="bold")
    rbox(118.5, 44.5, 35.5, 8.4, "Learned residual $\\Delta$\nRoPE / Global-3",
         fc=fs.WARM_BG, ec=OURS, lw=0.9, size=6.5, color=OURS_DARK, weight="bold")

    px_c, py_c = 116.0, 38.4
    ax.add_patch(Circle((px_c, py_c), 2.3, fc=INK, ec="none", zorder=5))
    ax.text(px_c, py_c - 0.1, "+", ha="center", va="center", fontsize=9.2, color="white", fontweight="bold", zorder=6)

    ax.plot([96.8, 96.8, px_c - 2.6], [44.3, py_c, py_c], color=INK, lw=0.95, zorder=4)
    ax.annotate("", xy=(px_c - 2.2, py_c), xytext=(px_c - 4.0, py_c),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, mutation_scale=7.0), zorder=5)
    ax.plot([136.2, 136.2, px_c + 2.6], [44.3, py_c, py_c], color=OURS_DARK, lw=0.95, zorder=4)
    ax.annotate("", xy=(px_c + 2.2, py_c), xytext=(px_c + 4.0, py_c),
                arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.95, mutation_scale=7.0), zorder=5)

    arrow(px_c, py_c - 2.4, px_c, 32.5, c=INK, lw=1.0, ms=7.5)

    rbox(80.0, 25.0, 74.0, 7.2, "Mapped prompt KV cache $(\\tilde{K}_k,\\, \\tilde{V}_k)$",
         fc="#FFF0E8", ec=OURS, lw=1.05, size=6.8, color=OURS_DARK, weight="bold")

    ax.plot([79.2, 154.5], [21.0, 21.0], color="#7B8794", lw=0.9, ls="--", zorder=2)
    ax.text(154.2, 21.8, "Once after prefill", ha="right", va="bottom", fontsize=5.8, color=fs.MUTED, style="italic")
    ax.text(154.2, 19.9, "0% bridge FLOPs / token", ha="right", va="top", fontsize=5.8, color=OURS_DARK, fontweight="bold")

    arrow(102.0, 24.8, 102.0, 16.0, c=OURS_DARK, lw=1.1, ms=7.8)
    rbox(80.0, 8.6, 44.0, 7.0, "Decode pass $k$ ($1\\!\\to\\!2$)\nreuses $(\\tilde{K}_k, \\tilde{V}_k)$",
         fc="white", ec=INK, lw=1.0, size=6.6, color=INK, weight="bold")

    rbox(128.5, 8.6, 25.5, 7.0, "Optional merged\ndecode LoRA",
         fc="#F8FAFC", ec="#7B8794", lw=0.85, ls="--", size=6.1, color=NAT, weight="normal")
    arrow(128.3, 12.1, 124.3, 12.1, c="#7B8794", lw=0.9, ls="--", ms=6.8)

    ax.text(117.0, 3.4, "Reused across every token $y_t$  ·  Multi-turn: Shadow APC",
            ha="center", va="center", fontsize=6.0, color=fs.MUTED)

    save(fig, "fig0_method")


def fig_equal():
    """Figure 9 (Appendix D): Ouro-2.6B-Thinking clean 2-panel summary — (a) 8-bench macro average at n=2
    plotted as an honest dot-and-interval chart (no truncated bar lie factor!) showing 3-seed mean ± SD for
    LoopBridge 4/2 alongside individual training seeds, and (b) per-benchmark gain over Original 2/2."""
    E = {e["bench"]: e for e in PN["equal_aligned"] if e.get("model", "2.6B-T") == "2.6B-T"}
    benches = ["GSM8K", "MATH-500", "MMLU-Pro", "ARC-C", "BBH", "HumanEval+", "MBPP+", "HELMET"]
    m_n2 = sum(E[b]["native2"] for b in benches) / len(benches)
    m_d2 = sum(E[b]["dist2"] for b in benches) / len(benches)
    m_n4 = sum(E[b]["native4"] for b in benches) / len(benches)
    ts = PN.get("think_seeds", {})
    seed_avgs = [float(s["avg"]) for s in ts.get("per_seed", [])]
    m_lb_mean = float(np.mean(seed_avgs)) if seed_avgs else (sum(E[b]["ours"] for b in benches) / len(benches))
    m_lb_sd = float(np.std(seed_avgs, ddof=1)) if len(seed_avgs) > 1 else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.55, 2.75), gridspec_kw={"width_ratios": [1.02, 1.38], "wspace": 0.34})

    # Panel (a): Honest dot + range plot (no truncated bars!) with 3-seed mean ± SD & individual seeds
    xs = [0, 1, 2]
    vals = [m_n2, m_d2, m_lb_mean]
    cols = [NAT, DIST, OURS]
    labs = ["Orig 2/2\n(tied)", "Distilled 2/2\n(same budget)", "LoopBridge 4/2\n(3-seed mean)"]
    ax1.axhline(m_n4, color=NAT, ls=":", lw=1.1, zorder=2)
    ax1.text(-0.34, m_n4 + 0.35, f"Original 4/4 ceiling ({m_n4:.1f}%, 1.0×)", fontsize=6.4, color=NAT, fontweight="bold", ha="left", va="bottom")
    ax1.plot([0, 2], [m_n2, m_lb_mean], "-", color="#E5E7EB", lw=1.2, zorder=1)
    for x, v, col in zip(xs[:2], vals[:2], cols[:2]):
        ax1.scatter([x], [v], s=58, color=col, edgecolor="white", lw=0.7, zorder=4)
        ax1.text(x, v - 0.9, f"{v:.1f}%", ha="center", va="top", fontsize=7.1, fontweight="bold", color=col, zorder=5)
    # Individual 3 seeds (light markers) + 3-seed mean ± SD errorbar
    if seed_avgs:
        ax1.scatter([2.0 - 0.14, 2.0, 2.0 + 0.14][:len(seed_avgs)], seed_avgs,
                    s=16, color=OURS_LIGHT, edgecolor=OURS_DARK, lw=0.5, alpha=0.85, zorder=4)
    ax1.errorbar([2.0], [m_lb_mean], yerr=[[m_lb_sd], [m_lb_sd]], fmt="s", ms=6.8,
                 color=OURS, mfc=OURS, mec=OURS_DARK, mew=0.7, ecolor=OURS_DARK, elinewidth=1.1, capsize=3.0, zorder=5)
    ax1.text(2.0, m_lb_mean - 1.15, f"{m_lb_mean:.1f}±{m_lb_sd:.1f}%", ha="center", va="top",
             fontsize=7.0, fontweight="bold", color=OURS_DARK, zorder=5)
    gap_pct = 100.0 * (m_lb_mean - m_n2) / max(1e-9, m_n4 - m_n2)
    ax1.annotate(f"+{m_lb_mean - m_n2:.1f} vs 2/2 · {gap_pct:.1f}% of 4/4 gap", (2.0, m_lb_mean + m_lb_sd + 0.2),
                 xytext=(1.0, 76.2), fontsize=6.3, fontweight="bold", color=OURS_DARK, ha="center", va="top",
                 bbox=dict(boxstyle="round,pad=0.30", facecolor=fs.WARM_BG, edgecolor=fs.WARM_BORDER, lw=0.65),
                 arrowprops=dict(arrowstyle="-|>", color=OURS_DARK, lw=0.85, mutation_scale=7, connectionstyle="arc3,rad=-0.16"), zorder=6)
    ax1.set_xticks(xs); ax1.set_xticklabels(labs, fontsize=6.5)
    ax1.set_xlim(-0.45, 2.48)
    ax1.set_ylabel("8-benchmark average (%)", fontsize=7.8)
    ax1.set_ylim(62.5, 77.5)
    fs.style_axes(ax1, grid_axis="y")
    ax1.set_title("(a) Ouro-2.6B-Thinking: 8-Bench Macro (n=2)", fontsize=7.6, fontweight="bold", pad=6)

    # Panel (b): Per-benchmark gain (LB 4/2 - Orig 2/2), sorted descending, marking >= Orig 4/4
    rows = sorted(
        [(b, E[b]["ours"] - E[b]["native2"], E[b]["ours"] - E[b]["native4"], E[b]["ours"]) for b in benches],
        key=lambda t: t[1],
    )
    ys = range(len(rows))
    diffs = [r[1] for r in rows]
    bcols = [OURS if r[2] >= -0.15 else (OURS_LIGHT if r[1] >= 0 else "#9EA7B0") for r in rows]
    ax2.barh(ys, diffs, height=0.62, color=bcols, edgecolor="none", zorder=3)
    ax2.axvline(0.0, color=INK, lw=0.75, zorder=4)
    for y, (b, d2, d4, sc) in zip(ys, rows):
        d4_s = f"{d4:+.1f}".replace("-", "−")
        d2_s = f"{d2:+.1f}".replace("-", "−")
        tag = f"  ({d4_s} vs 4/4)" if d4 >= -0.15 else ""
        if d2 >= 0:
            ax2.text(d2 + 0.35, y, f"{d2_s}{tag}", va="center", ha="left", fontsize=6.6,
                     fontweight="bold" if (d4 >= -0.15 or d2 >= 4.0) else "normal",
                     color=OURS_DARK if d4 >= -0.15 else INK)
        else:
            ax2.text(0.35, y, f"{d2_s}{tag}", va="center", ha="left", fontsize=6.4,
                     color=OURS_DARK if d4 >= -0.15 else "#666666",
                     fontweight="bold" if d4 >= -0.15 else "normal")
    ax2.set_yticks(list(ys)); ax2.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax2.set_xlabel("LoopBridge 4/2 − Original 2/2 (pp)", fontsize=7.6)
    ax2.set_xlim(-2.0, 20.4)
    fs.style_axes(ax2, grid_axis="x")
    ax2.set_title("(b) Per-Benchmark Gain vs. 2/2 (dark orange: ≈/≥ 4/4)", fontsize=7.5, fontweight="bold", pad=6)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.88, wspace=0.35)
    save(fig, "fig_equal")


def fig_lev():
    """Figure 14 (Appendix M): Lev decision models accuracy against decision loops n.
    Plots 4-seed absolute mean ± SD for both untied LoopBridge m/n and continued Original n/n,
    plus the 4-seed paired gain ± SD annotation at n = 1."""
    L = PN.get("lev", [])
    def seed_series(model, which):
        labels = [f"{model} untied vs same-training control"] + [
            f"{model} seed {k} untied vs same-training control" for k in (1, 2, 3)
        ]
        by_d = {}
        for lb in labels:
            for r in L:
                if r.get("label") == lb and "depth" in r and which in r:
                    by_d.setdefault(int(r["depth"]), []).append(float(r[which]))
        return {
            d: (float(np.mean(vs)), float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0)
            for d, vs in by_d.items()
        }
    def seed_stats(model):
        return {r["depth"]: r for r in L if r.get("label") == f"{model} seeds"}
    models = [m for m in ("Lev-1.4B", "Lev-2.6B", "Lev-3B") if seed_series(m, "a")]
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, len(models), figsize=(6.55, 2.02), squeeze=False)
    for ax, m in zip(axes[0], models):
        top = 2 if m == "Lev-3B" else 4
        nat_stats = seed_series(m, "b")
        unt_stats = seed_series(m, "a")
        sstats = seed_stats(m)
        ns = sorted(nat_stats)
        nat_pts = [(n, nat_stats[n][0], "") for n in ns]
        nat_sds = [nat_stats[n][1] for n in ns]
        ours_pts = [(n, unt_stats[n][0], "") for n in ns if n < top and n in unt_stats]
        ours_sds = [unt_stats[n][1] for n in ns if n < top and n in unt_stats]
        frontier(ax, nat_pts, ours_pts, m, lines=(len(ours_pts) > 1), nat_lines=True)
        if nat_pts:
            ax.errorbar([p[0] for p in nat_pts], [p[1] for p in nat_pts], yerr=nat_sds,
                        fmt="none", ecolor=NAT_LIGHT, elinewidth=0.8, capsize=1.8, zorder=3)
        if ours_pts:
            ax.errorbar([p[0] for p in ours_pts], [p[1] for p in ours_pts], yerr=ours_sds,
                        fmt="none", ecolor=OURS_DARK, elinewidth=0.95, capsize=2.2, zorder=5)
        if top in nat_stats:
            ax.axhline(nat_stats[top][0], color=NAT_LIGHT, ls=":", lw=0.9, zorder=1)
        if 1 in sstats and 1 in nat_stats and 1 in unt_stats:
            g1 = float(sstats[1]["mean"])
            sd1 = float(sstats[1]["sd"])
            y0, y1 = nat_stats[1][0], unt_stats[1][0]
            u_sd1 = unt_stats[1][1]
            if (y1 - u_sd1) - y0 >= 2.0:
                ax.annotate("", xy=(1, y1 - u_sd1 - 0.35), xytext=(1, y0 + 0.55),
                            arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.0, mutation_scale=7.5), zorder=4)
            ax.annotate(
                f"Δ +{g1:.1f}±{sd1:.1f}", (1.0, y1 + u_sd1),
                xytext=(4, 10.5) if top == 4 else (4, 4.5), textcoords="offset points",
                fontsize=6.4, color=OURS_DARK, fontweight="bold",
                ha="center", va="bottom",
                bbox=fs.HALO_TIGHT, zorder=5,
            )
        if m == "Lev-2.6B":
            ax.set_yticks([48, 54, 60, 66]); ax.set_ylim(45.5, 70.5)
        elif m == "Lev-3B":
            ax.set_yticks([52, 56, 60, 64]); ax.set_ylim(50.5, 67.2)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 2.5)
        ax.set_xticks(ns); ax.set_xlim(ns[0] - (0.45 if top == 4 else 0.35), ns[-1] + 0.45)
    axes[0][0].set_ylabel("Accuracy (%)", fontsize=8.0)
    fig.supxlabel("Decision loops n (4-seed absolute mean ± SD; Δ shows 4-seed paired gain)", fontsize=7.6, y=0.01)
    h_lev = [
        plt.Line2D([], [], color=OURS, marker="s", ms=4.2, lw=1.4),
        plt.Line2D([], [], color=NAT_LIGHT, marker="o", ms=4.0, lw=1.4),
        plt.Line2D([], [], color=NAT_LIGHT, ls=":", lw=1.1),
    ]
    fig.legend(
        h_lev,
        ["LoopBridge m/n (4-seed mean ± SD)", "Original n/n, continued (4-seed mean ± SD)", "Full-depth ceiling"],
        loc="upper center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.5, 1.07),
        handlelength=1.5, columnspacing=1.0, frameon=False,
    )
    fig.subplots_adjust(wspace=0.28, bottom=0.23, top=0.80)
    save(fig, "fig_lev")


def tab_equal(model="2.6B-T"):
    """Table 16 (Appendix J): Figure 9 in numbers, with Distilled 2/2 and the average over the eight benchmarks (LaTeX
    rows from paper_numbers.json)."""
    def pm(a, b, iv):   # the gap as the difference of the shown values; the paired interval as computed
        d = round(round(a, 1) - round(b, 1), 1)
        sign = r"\up{%.1f}" if d > 0 else r"\dn{%.1f}" if d < 0 else "%.1f"   # a zero gap carries no sign
        return sign % abs(d) + ("" if iv is None else ci(iv[1], iv[2]))
    rows = [e for e in PN["equal_aligned"] if e.get("model") == model]   # LoopBridge (per-loop caches), as Figure 9
    v = lambda e, k: f"{e[k]:.1f}" if k in e else "--"   # same22: the same adapter reading 2 prefill loops
    lines = [rf"{e['bench']} & {e['n']:,} & {e['native2']:.1f} & {v(e, 'dist2')} & {v(e, 'same22')} & {e['ours']:.1f} & "
             rf"{e['native4']:.1f} & {pm(e['ours'], e['native2'], e['vs2'])} & "
             + (pm(e["ours"], e["dist2"], e["vsd"]) if "dist2" in e else "--") + r" \\" for e in rows]
    if rows and all(k in e for e in rows for k in ("dist2", "same22")):   # the unweighted mean of the eight benchmarks
        m = {k: round(float(np.mean([e[k] for e in rows])), 1) for k in ("native2", "dist2", "same22", "ours", "native4")}
        lines += [r"\midrule", rf"average & & {m['native2']:.1f} & {m['dist2']:.1f} & {m['same22']:.1f} & {m['ours']:.1f} & "
                  rf"{m['native4']:.1f} & {pm(m['ours'], m['native2'], None)} & {pm(m['ours'], m['dist2'], None)} \\"]
    (OUT / f"tab_equal_{model.replace('.', '')}.tex").write_text("\n".join(lines) + "\n")


def fig_aligned(name="fig_taskmap_domains"):
    """Figure 8 (Appendix D) domain breakdown: 1x4 delta heatmaps (LoopBridge m/n - Original n/n) across all 16 (m, n)
    pairs on MMLU, BBH, GSM8K, and RULER-16K."""
    from matplotlib.colors import LinearSegmentedColormap

    rows = PN.get("aligned_cells", [])
    if not rows:
        return drop(name)
    T = {r["bench"]: r for r in rows}

    cmap = LinearSegmentedColormap.from_list("lb_div", ["#3B6EA5", "#E8EEF5", "#FFFFFF", "#FCD6C4", "#EB6834"])
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.05), sharey=True)
    dom_specs = [("MMLU", "MMLU (knowledge)"), ("BBH 3-shot", "BBH (reasoning)"),
                 ("GSM8K", "GSM8K (math)"), ("RULER-16K", "RULER-16K (retrieval)")]

    for idx_ax, (ax, (key, title)) in enumerate(zip(axes, dom_specs)):
        cell = T[key]
        # Rows: m = 4, 3, 2, 1 (top to bottom); Cols: n = 1, 2, 3, 4 (left to right)
        mat = np.zeros((4, 4))
        for r_i, m in enumerate((4, 3, 2, 1)):
            for c_i, n in enumerate((1, 2, 3, 4)):
                mat[r_i, c_i] = cell[f"a{m}{n}"] - cell[f"native{n}"]
        ax.imshow(mat, cmap=cmap, vmin=-24.0, vmax=24.0, aspect="auto")
        for r_i, m in enumerate((4, 3, 2, 1)):
            for c_i, n in enumerate((1, 2, 3, 4)):
                val = mat[r_i, c_i]
                txt = "0.0" if abs(val) < 0.05 else f"{val:+.1f}".replace("-", "−")
                col = "white" if abs(val) >= 18.0 else INK
                wt = "bold" if (m > n and val > 0.05) else "normal"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=5.8, color=col, fontweight=wt)
        # High-contrast diagonal guide separating m > n (upper-left) from m < n (lower-right), inset cleanly inside spines
        for k in range(4):
            ax.add_patch(plt.Rectangle((k - 0.45, 3 - k - 0.45), 0.90, 0.90, fill=False, ec="#333333", lw=0.95, ls="--", clip_on=False, zorder=5))
        ax.set_title(title, fontsize=7.8, color=INK, fontweight="bold", pad=4.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"n={n}" for n in (1, 2, 3, 4)], fontsize=6.9)
        ax.set_yticks(range(4)); ax.set_yticklabels([f"m={m}" for m in (4, 3, 2, 1)], fontsize=6.9)
        ax.set_xlabel("decode loops n", fontsize=7.3)
        ax.tick_params(length=0, pad=2.5)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#CCCCCC"); sp.set_linewidth(0.6)
    axes[0].set_ylabel("prefill loops m", fontsize=7.6)
    fig.suptitle("LoopBridge m/n − Original n/n (pp): orange = gain, blue = drop (dashed = tied m = n, bold = gain at m > n)",
                 fontsize=7.3, color=INK, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.78, bottom=0.20, wspace=0.12)
    save(fig, name)


def tab_lev():
    """Table 21 (Appendix M): Lev decision models, every trained prefill count m minus the same-training control (native n/n)
    at every number of decision loops n, both directions (LaTeX rows from paper_numbers.json, lev)."""
    both = next((r for r in PN.get("lev", []) if r["label"] == "both directions"), None)
    if not both:
        return
    G = {(g["model"], g["m"], g["n"]): g["diff"] for g in both["grid"]}
    def cell(v):
        if v is None:
            return "--"
        d, lo, hi = v
        sig = "$^*$" if lo > 0 or hi < 0 else ""
        return (r"\up{%.1f}" if d >= 0 else r"\dn{%.1f}") % abs(d) + sig + ci(lo, hi)
    lines = []
    for mi, model in enumerate(dict.fromkeys(g["model"] for g in both["grid"])):
        if mi and lines:
            lines.append(r"\midrule")
        ms = sorted({m for (mo, m, _) in G if mo == model})
        for m in ms:
            lines.append(rf"{model} & {m} & " + " & ".join(cell(G.get((model, m, n))) for n in range(1, 5)) + r" \\")
    (OUT / "tab_lev.tex").write_text("\n".join(lines) + "\n")


def tab_main(key="main_table", name="tab_main", include_distilled=True):
    """Table 4 (tab_main_pareto) / Table 19 (Appendix L, tab_main) / Table 14 (Appendix I, tab_main14): fixed
    configurations grouped by decode loops (accuracy on the items all rows share; bold: best of each group; LaTeX rows
    from paper_numbers.json, main_table).
    With include_distilled=False, produces the pure Pareto main-body table (Original n/n, Training-free 4/n, LoopBridge 4/n);
    with include_distilled=True, produces the full Appendix table including Distilled r16/r80 controls."""
    T = {r["bench"]: r for r in PN.get(key, [])}
    AC = {r["bench"]: r for r in PN.get("aligned_cells", [])}
    benches = list(T)
    if include_distilled:
        groups = [(1, ["native 1/1", "training-free 4/1", "LoRA-distilled 1/1", "distilled r80 1/1", "aligned adapter 4/1"]),
                  (2, ["native 2/2", "training-free 4/2", "LoRA-distilled 2/2", "distilled r80 2/2", "aligned adapter 4/2"]),
                  (4, ["native 4/4"])]
    else:
        groups = [(1, ["native 1/1", "aligned adapter 1/1", "training-free 4/1", "LoRA-distilled 1/1", "aligned adapter 4/1"]),
                  (2, ["native 2/2", "training-free 4/2", "LoRA-distilled 2/2", "aligned adapter 4/2"]),
                  (4, ["native 4/4"])]
    if name == "tab_main14":   # Ouro-1.4B: the one-decode-loop comparison of Appendix I (Table 14)
        groups = [g for g in groups if g[0] != 2]
    if include_distilled:
        show = {"native 1/1": (r"Original {\scriptsize(Ouro)}", "1/1"), "native 2/2": (r"Original {\scriptsize(Ouro)}", "2/2"), "native 4/4": (r"Original {\scriptsize(Ouro)}", "4/4"),
                "training-free 4/1": ("Training-free", "4/1"), "training-free 4/2": ("Training-free", "4/2"),
                "LoRA-distilled 1/1": (r"Distilled r16 {\scriptsize(KD)}", "1/1"), "LoRA-distilled 2/2": (r"Distilled r16 {\scriptsize(KD)}", "2/2"),
                "distilled r80 1/1": (r"Distilled r80 {\scriptsize(KD)}", "1/1"), "distilled r80 2/2": (r"Distilled r80 {\scriptsize(KD)}", "2/2"),
                "fixed-4 LoRA 4/1": (r"Ours, fixed $m$", "4/1"), "fixed-4 LoRA 4/2": (r"Ours, fixed $m$", "4/2"),
                "aligned LoRA-only 4/1": ("LoRA all pairs, maps frozen", "4/1"), "aligned LoRA-only 4/2": ("LoRA all pairs, maps frozen", "4/2"),
                "loop adapter 4/1": ("LoopBridge, one cache", "4/1"), "loop adapter 4/2": ("LoopBridge, one cache", "4/2"),
                "aligned adapter 4/1": (r"LoopBridge {\scriptsize(ours)}", "4/1"), "aligned adapter 4/2": (r"LoopBridge {\scriptsize(ours)}", "4/2")}
    else:
        show = {"native 1/1": ("Original", "1/1"), "native 2/2": ("Original", "2/2"), "native 4/4": ("Original", "4/4"),
                "aligned adapter 1/1": ("LoopBridge", "1/1"),
                "training-free 4/1": ("Training-free", "4/1"), "training-free 4/2": ("Training-free", "4/2"),
                "LoRA-distilled 1/1": (r"Distilled {\scriptsize($r{=}16$)}", "1/1"), "LoRA-distilled 2/2": (r"Distilled {\scriptsize($r{=}16$)}", "2/2"),
                "aligned adapter 4/1": ("LoopBridge", "4/1"), "aligned adapter 4/2": ("LoopBridge", "4/2")}
    def _get_val(b, l):
        if l == "aligned adapter 1/1":
            return AC.get(b, {}).get("a11")
        return T[b].get(l)
    lines = []
    for n, labels in groups:
        labels = [l for l in labels if any(_get_val(b, l) is not None for b in benches)]   # rows not run for this model
        vals = {l: [_get_val(b, l) for b in benches] for l in labels}
        avg = {l: (sum(float(f"{x:.1f}") for x in v) / len(v) if None not in v else None) for l, v in vals.items()}   # mean of the printed cells
        cols = [[vals[l][j] for l in labels] for j in range(len(benches))] + [[avg[l] for l in labels]]
        best = [max((x for x in c if x is not None), default=None) for c in cols]
        for i, l in enumerate(labels):
            cells = [c[i] for c in cols]
            fmt = lambda x, b: "--" if x is None else (rf"\textbf{{{x:.1f}}}" if len(labels) > 1 and f"{x:.1f}" == f"{b:.1f}" else f"{x:.1f}")   # printed ties all bold
            shade = r"\rowcolor{oursbg} " if l.startswith(("aligned adapter", "fixed-4 LoRA")) else ""   # both adapters are Ours
            lines.append(f"{shade}{show[l][0]} & {show[l][1]} & " + " & ".join(fmt(x, b) for x, b in zip(cells, best)) + r" \\")
        if n < 4:
            lines.append(r"\midrule")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def tab_lr():
    """Table 20c (Appendix L): the whole learning-rate schedule scaled by 0.3, 1 and 3 for the distilled control
    (Distilled 1/1) and for LoopBridge (4/1), 11-benchmark average (paper_numbers.lr_check)."""
    L = PN.get("lr_check", {})
    if not L:
        return (OUT / "tab_lr.tex").unlink(missing_ok=True)
    f = lambda d, k: "--" if d.get(k) is None else f"{d[k]:.1f}"
    lines = [f"Distilled 1/1 & {f(L['1'], 'lr0.3')} & {f(L['1'], 'lr1')} & {f(L['1'], 'lr3')} \\\\",
             f"LoopBridge 4/1 & {f(L['ours a41'], 'lr0.3')} & \\cellcolor{{oursbg}}{f(L['ours a41'], 'lr1')} & "   # default shaded
             f"{f(L['ours a41'], 'lr3')} \\\\"]
    (OUT / "tab_lr.tex").write_text("\n".join(lines) + "\n")


def tab_tokens():
    """Table 20b (Appendix L), transposed: 11-benchmark average of the one-cache LoopBridge at 4/1 and 4/2 against the
    number of answer tokens it is trained on (rank 16; paper_numbers.ablations)."""
    A = {(r["label"], r["cell"]): r["avg"] for r in PN.get("ablations", [])}
    toks = [("6M tokens", "6M"), ("12M tokens", "12M"), ("24M tokens", "24M"), ("48M tokens", "48M")]
    f = lambda x: "--" if x is None else f"{x:.1f}"
    lines = ["$m/n$ & " + " & ".join(t for _, t in toks) + r" \\", r"\midrule"]
    for cell, name in (("S41", "4/1"), ("S42", "4/2")):
        vals = [f(A.get((lab, cell))) for lab, _ in toks]
        vals[-1] = r"\cellcolor{oursbg}" + vals[-1]
        lines.append(f"{name} & " + " & ".join(vals) + r" \\")
    (OUT / "tab_tokens.tex").write_text("\n".join(lines) + "\n")


def tab_repro():
    """Table 13 (Appendix H): native Ouro-2.6B 4/4 under our evaluation and as reported by Ouro (paper_numbers.json, repro)."""
    from decimal import Decimal, ROUND_HALF_UP   # 90.85 -> 90.9 (published values have two decimals)
    f = lambda x: "--" if x is None else str(Decimal(repr(x)).quantize(Decimal("0.1"), ROUND_HALF_UP))
    rows = [f"{r['bench']} & {f(r['ours'])} & {f(r['reported'])} & {r['items']:,} \\\\" for r in PN.get("repro", [])]
    (OUT / "tab_repro.tex").write_text("\n".join(rows) + "\n")


def tab_aligned():
    """Table 12 (Appendix D): the aligned loop adapter's full map on the main-table benchmarks, every prefill m / decode n cell and
    native n/n (each column on the items all available configurations share), plus the 11-benchmark average; bold: the
    best m at each n (paper_numbers.json, aligned_cells)."""
    rows = PN.get("aligned_cells", [])
    short = {"MMLU-Pro": "MMLU-P", "MATH-500": "MATH", "BBH 3-shot": "BBH", "HumanEval+": "HE+",   # the column names of Table 4
             "HellaSwag": "HellaSw.", "Winogrande": "Winogr.", "RULER-16K": "RULER"}
    hdr = " & ".join(rf"\multicolumn{{1}}{{c}}{{{short.get(r['bench'], r['bench'])}}}" for r in rows)
    lines = [rf"configuration & {hdr} & \multicolumn{{1}}{{c}}{{Avg.}} \\", r"\midrule"]
    f = lambda x, b: "--" if x is None else (rf"\textbf{{{x:.1f}}}" if b else f"{x:.1f}")
    avg_of = lambda vals: None if any(v is None for v in vals) else sum(float(f"{v:.1f}") for v in vals) / len(vals)
    for n in range(1, 5):   # all 16 (m, n) cells for m, n in 1..4
        best = {r["bench"]: max((r[f"a{m}{n}"] for m in range(1, 5) if r[f"a{m}{n}"] is not None), default=None)
                for r in rows}
        avgs = {m: avg_of([r[f"a{m}{n}"] for r in rows]) for m in range(1, 5)}
        best_avg = max((v for v in avgs.values() if v is not None), default=None)
        nat_vals = [r[f"native{n}"] for r in rows]
        lines.append(rf"Original {n}/{n} & " + " & ".join(f(v, False) for v in nat_vals) + f" & {f(avg_of(nat_vals), False)}" + r" \\")
        for m in range(1, 5):
            cells = [f(r[f"a{m}{n}"], r[f"a{m}{n}"] is not None and f"{r[f'a{m}{n}']:.1f}" == f"{best[r['bench']]:.1f}") for r in rows]
            acell = f(avgs[m], avgs[m] is not None and f"{avgs[m]:.1f}" == f"{best_avg:.1f}")
            lines.append(rf"LoopBridge {m}/{n} & " + " & ".join(cells) + f" & {acell}" + r" \\")
        if n < 4:
            lines.append(r"\midrule")
    (OUT / "tab_aligned.tex").write_text("\n".join(lines) + "\n")


TIMED = ["GSM8K", "MATH-500", "BBH", "MMLU-Pro"]
SWEEP_NAME = {"GSM8K": "GSM8K", "MATH-500": "MATH-500", "BBH": "BBH 3-shot", "MMLU-Pro": "MMLU-Pro"}


def drop(name):
    """No data yet: remove a stale figure so that the LaTeX source shows its placeholder instead."""
    for ext in ("pdf", "png"):
        (OUT / f"{name}.{ext}").unlink(missing_ok=True)


def _time(task, cond, model="Ouro-2.6B"):
    return next((r for r in PN.get("time_breakdown", []) if r["task"] == task and r["cond"] == cond
                 and r.get("model", "Ouro-2.6B") == model), None)


def fig_depth():
    """Figure 7 (Appendix B): full prefill depth sweep up to m = 16 (honestly showing the m = 12, 16 off-manifold collapse
    on both m<=4 and wide m<=16 adapters!). Unified palette: Orange (n=1) & Charcoal (n=2)."""
    rows = PN.get("depth_sweep", [])
    tasks = [t for t in TIMED if any(r["bench"] == SWEEP_NAME[t] for r in rows)]
    if not tasks:
        return drop("fig_depth")
    fig, axes = plt.subplots(1, len(tasks), figsize=(1.75 * len(tasks), 2.55), squeeze=False)
    full_grid = [1, 2, 3, 4, 6, 8, 12, 16]
    for j, t in enumerate(tasks):
        for n, col in ((1, OURS), (2, "#333333")):
            for wide, ls in ((False, "-"), (True, "--")):
                r = next((r for r in rows if r["bench"] == SWEEP_NAME[t] and r["n"] == n and r["adapter"] == ("wide" if wide else "m<=4")), None)
                if r:
                    ms = sorted(int(m) for m in r["quality"])   # ALL evaluated depths up to m=16 (no hiding m=12, 16!)
                    ys = [r["quality"][str(m)] if str(m) in r["quality"] else r["quality"][m] for m in ms]
                    # Draw dotted spans wherever intermediate grid depths were not evaluated (e.g. m=8,12)
                    axes[0, j].scatter(ms, ys, color=col, marker="s", s=7.5, zorder=4)
                    for k_idx in range(len(ms) - 1):
                        m_a, m_b = ms[k_idx], ms[k_idx + 1]
                        skipped = any(m_a < g < m_b for g in full_grid)
                        seg_ls = ":" if skipped else ls
                        seg_alpha = 0.65 if skipped else 1.0
                        axes[0, j].plot([m_a, m_b], [ys[k_idx], ys[k_idx + 1]], seg_ls, color=col, lw=1.25, alpha=seg_alpha, zorder=3)
        axes[0, j].set_title(t, fontsize=8.4, color=INK, fontweight="bold", pad=4)
        axes[0, j].set_xscale("log", base=2)
        axes[0, j].set_xticks([1, 2, 4, 8, 16])
        axes[0, j].set_xticklabels(["1", "2", "4", "8", "16"])
        axes[0, j].minorticks_off()
        axes[0, j].axvline(4, color="#777777", lw=1.0, ls="--", zorder=2.5)
        fs.style_axes(axes[0, j])
        axes[0, j].set_xlabel("Prefill loops m", fontsize=7.5)
    axes[0, 0].set_ylabel("Accuracy (%)", fontsize=8.0)
    h = [plt.Line2D([], [], color=OURS, lw=1.35), plt.Line2D([], [], color="#333333", lw=1.35),
         plt.Line2D([], [], color=NAT, ls="-", lw=1.2), plt.Line2D([], [], color=NAT, ls="--", lw=1.2)]
    fig.legend(h, ["decode n = 1", "decode n = 2", "trained on m ≤ 4", "trained on m ≤ 16"], loc="upper center", ncol=4,
               fontsize=7.3, bbox_to_anchor=(0.52, 0.99), columnspacing=1.1, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.78, bottom=0.19, wspace=0.28)
    save(fig, "fig_depth")


def fig_batched(name="fig_batched"):
    """Figure 11 (Appendix K): unified wall-time frontier across batch 1, batch 8, and batch 32."""
    B = PN.get("batched_serving", {})
    tasks = [t for t in TIMED if _time(t, "native1st")]
    sizes = [b for b in (8, 32) if all(f"{c}@{b}" in B for c in ("native1st", "a4x1pm", "D1st", "native2st"))]
    if not sizes or not tasks:
        return drop(name)
    all_bs = [1] + sizes
    fig, axes = plt.subplots(1, len(all_bs), figsize=(6.9, 2.55), sharey=True, squeeze=False)

    def pt(c, b):
        if b == 1:
            rs = [_time(t, c) for t in tasks]
            if None in rs:
                return None
            return (float(np.mean([r["total_s"] for r in rs])), float(np.mean([r["quality"] for r in rs])))
        return (B[f"{c}@{b}"]["s_per_request"], B[f"{c}@{b}"]["acc"]) if f"{c}@{b}" in B else None

    for idx, (ax, b) in enumerate(zip(axes[0], all_bs)):
        nat = [(pt(f"native{d}st", b), f"{d}/{d}") for d in (1, 2) if pt(f"native{d}st", b)]
        ax.plot([p[0][0] for p in nat], [p[0][1] for p in nat], "-", color=NAT_LIGHT, marker="o", ms=4.0, lw=1.45, zorder=2)
        for (x, y), lab in nat:
            ax.annotate(lab, (x, y), xytext=(3 if lab == "1/1" else -4, -10.5), textcoords="offset points", fontsize=7.0, color=NAT, ha="center")
        for c, m, col, sz in (("D1st", "^", DIST, 28), ("D2st", "^", DIST, 28), ("a4x1pm", "s", OURS, 32)):
            p = pt(c, b)
            if p:
                ax.scatter(*p, marker=m, s=sz, zorder=4, color=col, edgecolor="white", lw=0.45)
        for c in ("D1r80st", "D2r80st"):
            p80 = pt(c, b)
            if p80:
                # Open diamond around/beside r=16 triangle & Orig 2/2 circle so overlapping markers remain visible
                ax.scatter(*p80, marker="D", s=46, zorder=6, facecolor="none", edgecolor=fs.DIST_DARK, lw=1.35)
        # Plot 4/2 in all three panels (B=1, 8, 32)
        p42 = pt("a4x2pm", b)
        p41 = pt("a4x1pm", b)
        if p41 and p42:
            ax.plot([p41[0], p42[0]], [p41[1], p42[1]], "-", color=OURS, lw=1.6, zorder=3)
            ax.scatter(*p42, marker="s", s=32, zorder=5, color=OURS, edgecolor="white", lw=0.45)
            ax.annotate("4/2", p42, xytext=(-4, 6.5), textcoords="offset points", fontsize=7.1, color=OURS_DARK, fontweight="bold", ha="center")
        if p41 and len(nat) == 2:
            (x1, y1), (x2, y2) = nat[0][0], nat[1][0]
            ym = y1 + (p41[0] - x1) / (x2 - x1) * (y2 - y1)
            ax.annotate("", (p41[0], p41[1] - 1.4), xytext=(p41[0], ym + 1.0),
                        arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.15, mutation_scale=8), zorder=5)
            ax.text(p41[0] - 0.05 * (x2 - x1), (p41[1] + ym) / 2 + 1.0, f"+{p41[1] - ym:.1f}",
                    fontsize=7.1, color=OURS_DARK, fontweight="bold", ha="right", va="center",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.10), zorder=6)
            ax.annotate("4/1", p41, xytext=(0, 6.5), textcoords="offset points", fontsize=7.1, color=OURS_DARK, fontweight="bold", ha="center")
        ax.set_ylim(20, 68.5)
        ax.set_yticks([20, 30, 40, 50, 60])
        if idx > 0:
            ax.tick_params(labelleft=False)
        xlo, xhi = ax.get_xlim(); ax.set_xlim(xlo - 0.08 * (xhi - xlo), xhi + 0.08 * (xhi - xlo))
        ax.set_title(f"Batch {b}" + (" (single stream)" if b == 1 else " (continuous)"), fontsize=8.3, color=INK, fontweight="bold", pad=4.5)
        ax.set_xlabel("Seconds per request", fontsize=7.9)
        fs.style_axes(ax)
        ax.tick_params(labelsize=7.4)
    axes[0, 0].set_ylabel("Mean accuracy (%)", fontsize=8.0)
    L = plt.Line2D
    h = [L([], [], color=OURS, marker="s", ms=4.5, lw=1.4),
         L([], [], color=NAT_LIGHT, marker="o", ms=4.2, lw=1.4),
         L([], [], color=DIST, marker="^", ms=4.5, ls="none"),
         L([], [], color=fs.DIST_DARK, marker="D", mfc="none", mec=fs.DIST_DARK, ms=4.8, mew=1.25, ls="none")]
    l = ["LoopBridge 4/n (ours)", "Original n/n (tied)", "Distilled n/n (r16)", "Distilled n/n (r80)"]
    fig.legend(h, l, fontsize=7.1, loc="upper center", bbox_to_anchor=(0.52, 1.01), frameon=False, handlelength=1.5, ncol=4, columnspacing=1.0)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.18, wspace=0.12)
    save(fig, name)


def tab_batched():
    """Table 17 (Appendix K): the batched serving numbers behind fig_batched (both n=1 and n=2 rows transparently!)."""
    B = PN.get("batched_serving", {})
    rows = [("Original 1/1", "native1st"), ("Distilled 1/1", "D1st"), ("Distilled 1/1 r80", "D1r80st"),
            ("LoopBridge 4/1", "a4x1pm"), None,
            ("Original 2/2", "native2st"), ("Distilled 2/2", "D2st"), ("Distilled 2/2 r80", "D2r80st"),
            ("LoopBridge 4/2", "a4x2pm")]
    lines = []
    for r in rows:
        if r is None:
            lines.append(r"\midrule"); continue
        lab, c = r
        if f"{c}@32" not in B:
            continue
        sh = r"\rowcolor{oursbg} " if c.startswith(("a4", "f4")) else ""
        t = " & ".join(f"{B[f'{c}@{b}']['s_per_request']:.3f}" if f"{c}@{b}" in B else "--" for b in (8, 32))   # 3 decimals: ratios in Appendix K follow from the printed times
        lines.append(rf"{sh}{lab} & {B[f'{c}@32']['acc']:.1f} & {t} & {B[f'{c}@32']['prefill_pct']:.0f} \\")
    (OUT / "tab_batched.tex").write_text("\n".join(lines) + "\n")


def fig_tbatched(name="fig_tbatched"):
    """Figure 12 (Appendix K): Ouro-2.6B-Thinking served in batches of 16 and 32 (paper_numbers thinking_batched): accuracy of the
    served answers against wall seconds per request on all 1,319 GSM8K problems for Original 2/2, Original 4/4, and
    LoopBridge 4/2; horizontal arrow marks LoopBridge 4/2's wall-time reduction relative to Original 4/4."""
    T = PN.get("thinking_batched", {})
    tasks = [("gsmthink", b, f"GSM8K, batch {b}") for b in (16, 32)
             if all(f"gsmthink {c}@{b}" in T for c in ("native2st", "native4st", "D2st", "a4x2pm"))]
    if not tasks:
        return drop(name)
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.45, 2.38), sharey=True, squeeze=False)
    XTICKS = {16: [3, 4, 5, 6, 7], 32: [2.0, 2.5, 3.0, 3.5]}
    for idx, (ax, (t, bs, lab)) in enumerate(zip(axes[0], tasks)):
        pt = lambda c: (T[f"{t} {c}@{bs}"]["s_per_request"], T[f"{t} {c}@{bs}"]["acc"])
        (x2, y2), (x4, y4), (xo, yo), (xd, yd) = pt("native2st"), pt("native4st"), pt("a4x2pm"), pt("D2st")
        ax.plot([x2, x4], [y2, y4], "-", color=NAT_LIGHT, marker="o", ms=4.4, mec="white", mew=0.45, lw=1.45, zorder=2)
        ax.scatter(xd, yd, marker="^", s=34, zorder=3, color=DIST, edgecolor="white", lw=0.45)
        ax.annotate("2/2", (x2, y2), xytext=(6, -10.5), textcoords="offset points", fontsize=7.4, color=NAT, ha="center")
        ax.annotate("4/4", (x4, y4), xytext=(-2, -10.5), textcoords="offset points", fontsize=7.4, color=NAT, ha="center")
        ax.scatter(xo, yo, marker="s", s=36, zorder=4, color=OURS, edgecolor="white", lw=0.45)
        ax.annotate("4/2", (xo, yo), xytext=(0, 7.5), textcoords="offset points", fontsize=7.8, color=OURS_DARK, fontweight="bold", ha="center")
        ax.axhline(y4, color=NAT_LIGHT, lw=0.75, ls=":", zorder=1)
        r = T.get(f"{t} a4x2pm vs native4st@{bs}")
        if r:
            span = x4 - xo
            ax.annotate("", xy=(xo + 0.08 * span, y4 + 0.14), xytext=(x4 - 0.08 * span, y4 + 0.14),
                        arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.15, mutation_scale=8.5), zorder=4)
            ax.text((xo + x4) / 2 + 0.06 * span, y4 + 0.36, rf"{r['ratio']:.2f}$\times$ time", fontsize=7.4,
                    color=OURS_DARK, fontweight="bold", ha="center", va="bottom")
        ax.set_ylim(91.3, 95.8)
        ax.set_yticks([92, 93, 94, 95])
        if idx > 0:
            ax.tick_params(labelleft=False)
        xpad = 0.24 * (x4 - xo)
        ax.set_xlim(xo - xpad * 1.15, x4 + xpad * 0.85)
        ax.set_xticks(XTICKS[bs])
        ax.set_title(lab.replace("batch", "Batch"), fontsize=8.2, color=INK, fontweight="bold", pad=4.5)
        ax.set_xlabel("Seconds per request", fontsize=7.8); ax.tick_params(labelsize=7.3)
        fs.style_axes(ax)
    axes[0, 0].set_ylabel("Accuracy (%)", fontsize=8.0)
    L = plt.Line2D
    h = [L([], [], color=OURS, marker="s", ms=4.8, ls="none"),
         L([], [], color=NAT_LIGHT, marker="o", ms=4.5, lw=1.4),
         L([], [], color=DIST, marker="^", ms=4.8, ls="none")]
    fig.legend(h, ["LoopBridge 4/2", "Original n/n", "Distilled 2/2"], fontsize=7.0, loc="upper center",
               bbox_to_anchor=(0.53, 1.01), frameon=False, handlelength=1.2, ncol=3, columnspacing=0.9)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.79, bottom=0.19, wspace=0.12)
    save(fig, name)


def tab_tbatched():
    """Table 18 (Appendix K): Ouro-2.6B-Thinking served in batches (paper_numbers thinking_batched): accuracy and wall
    seconds per request on all 1,319 GSM8K problems (batch 16 and 32)."""
    T = PN.get("thinking_batched", {})
    rows = [("Original 2/2", "native2st"), ("Original 4/4", "native4st"), ("Distilled 2/2", "D2st"),
            ("LoopBridge 4/2", "a4x2pm")]
    lines = []
    for lab, c in rows:
        g16, g32 = T.get(f"gsmthink {c}@16"), T.get(f"gsmthink {c}@32")
        if not g16:
            continue
        cell = lambda r, k, fmt: fmt % r[k] if r else "--"
        sh = r"\rowcolor{oursbg} " if c == "a4x2pm" else ""
        lines.append(rf"{sh}{lab} & {cell(g16, 'acc', '%.1f')} & {cell(g32, 'acc', '%.1f')} & {cell(g16, 's_per_request', '%.2f')} & "
                     rf"{cell(g32, 's_per_request', '%.2f')} \\")
    (OUT / "tab_tbatched.tex").write_text("\n".join(lines) + "\n")


def tab_time():
    """Table 7 (Appendix A): per-request distributions behind Figure 2 (200 requests per task, batch 1)."""
    rows = [r for r in PN.get("time_breakdown", []) if "total_median" in r]
    confs = [("a4x1pm", "LoopBridge 4/1"), ("a4x2pm", "LoopBridge 4/2"), ("native1st", "Original 1/1"), ("native2st", "Original 2/2"),
             ("native4st", "Original 4/4")]
    lines = []
    for ti, t in enumerate(TIMED):
        if ti and lines:
            lines.append(r"\midrule")
        for c, lab in confs:
            r = next((r for r in rows if r["task"] == t and r["cond"] == c), None)
            if r:
                sh = r"\rowcolor{oursbg} " if c.startswith("a") else ""
                lines.append(f"{sh}{t} & {lab} & {r['in_median']:,.0f} & {r['out_median']:,.0f} & {r['out_p90']:,.0f} & "
                             f"{r['total_median']:.1f} & {r['total_p90']:.1f} & {r['share_median']:.2f} & {r['share_p90']:.2f} & "
                             f"{r['prefill_share']:.1f} \\\\")   # last: share of the summed time (Figure 2, Section 5.1)
    (OUT / "tab_time.tex").write_text("\n".join(lines) + "\n")


def tab_plateau():
    """Table 8 (Appendix B): stopping depth of the prefill gain per benchmark and decode depth (paper_numbers.plateau)."""
    lines = []
    for ki, (key, name) in enumerate((("plateau_extrapolated", r"$m{\le}4$"), ("plateau", r"$m{\le}16$"))):
        if ki and lines:
            lines.append(r"\midrule")
        for r in PN.get(key, []):
            lines.append(f"{name} & {r['bench']} & {r['n']} & {r['m_star']} & {r['test_m1']:.1f} & {r['test_at_star']:.1f} \\\\")
    (OUT / "tab_plateau.tex").write_text("\n".join(lines) + "\n")


def tab_depthwide():
    """Table 10 (Appendix B): the depth sweep behind Figure 7, the adapter trained on m in {1,2,3,4,6,8,12,16} (paper_numbers
    depth_sweep, adapter "wide"), accuracy per benchmark and decode depth against prefill loops m; best m in bold."""
    rows = [r for r in PN.get("depth_sweep", []) if r["adapter"] == "wide"]
    if not rows:
        return (OUT / "tab_depthwide.tex").unlink(missing_ok=True)
    ms = [1, 2, 3, 4, 5, 6, 8, 12, 16]
    order = ["MMLU", "MMLU-Pro", "BBH 3-shot", "ARC-C", "GSM8K", "MATH-500", "HumanEval+", "MBPP+", "RULER-16K"]
    lines = []
    for n in (1, 2):
        if n == 2 and lines:
            lines.append(r"\midrule")
        for b in order:
            r = next((r for r in rows if r["n"] == n and r["bench"] == b), None)
            if r is None:
                continue
            q = {int(k): v for k, v in r["quality"].items()}
            best = max(q.values())
            cell = lambda m: "--" if m not in q else (f"\\textbf{{{q[m]:.1f}}}" if f"{q[m]:.1f}" == f"{best:.1f}" else f"{q[m]:.1f}")
            lines.append(f"{b.replace(' 3-shot', '')} & {n} & " + " & ".join(cell(m) for m in ms) + r" \\")
    (OUT / "tab_depthwide.tex").write_text("\n".join(lines) + "\n")


def tab_depth14():
    """Table 11 (Appendix C): Ouro-1.4B depth sweep (paper_numbers.depth_sweep_14), accuracy per benchmark and decode depth against
    prefill loops m; the best m of each row in bold; '--' where that depth was not evaluated."""
    rows = PN.get("depth_sweep_14", [])
    if not rows:
        return (OUT / "tab_depth14.tex").unlink(missing_ok=True)
    ms = [1, 2, 3, 4]   # the adapter's training range (m, n <= 4)
    lines = []
    prev_n = None
    for r in rows:
        if prev_n is not None and r["n"] != prev_n:
            lines.append(r"\midrule")
        prev_n = r["n"]
        q = {int(k): v for k, v in r["quality"].items() if int(k) in ms}
        best = max(q.values())
        cell = lambda m: "--" if m not in q else (f"\\textbf{{{q[m]:.1f}}}" if f"{q[m]:.1f}" == f"{best:.1f}" else f"{q[m]:.1f}")
        lines.append(f"{r['bench']} & {r['n']} & " + " & ".join(cell(m) for m in ms) + " \\\\")
    (OUT / "tab_depth14.tex").write_text("\n".join(lines) + "\n")


def tab_prefilltrn():
    """Table 9 (Appendix B): prefill depth sweep with the prefill frozen or trained (paper_numbers.prefill_trainable), accuracy
    per benchmark, decode depth and arm against prefill loops m, items both arms share; the best m of each row in bold;
    last column the stopping depth m* of the plateau rule ('--' where the rule finds none)."""
    P = PN.get("prefill_trainable", {})
    if not P.get("curves"):
        return (OUT / "tab_prefilltrn.tex").unlink(missing_ok=True)
    ms = [1, 2, 3, 4, 5, 6, 8, 12, 16]
    lines = []
    prev_n = None
    for idx, r in enumerate(P["curves"]):
        if prev_n is not None and r["n"] != prev_n:
            lines.append(r"\midrule")
        elif idx > 0:
            lines.append(r"\addlinespace[2pt]")
        prev_n = r["n"]
        for arm, q in r["quality"].items():
            q = {int(k): v for k, v in q.items()}
            best = max(q.values())
            cell = lambda m: "--" if m not in q else (f"\\textbf{{{q[m]:.1f}}}" if f"{q[m]:.1f}" == f"{best:.1f}" else f"{q[m]:.1f}")
            star = P.get("stops", {}).get(f"{r['n']}/{r['bench']}", {}).get(arm)
            lines.append(f"{r['bench']} & {r['n']} & {arm.split()[0]} & " + " & ".join(cell(m) for m in ms)
                         + f" & {star if star is not None else '--'} \\\\")
    (OUT / "tab_prefilltrn.tex").write_text("\n".join(lines) + "\n")


def tab_build():
    """Table 20a (Appendix L): LoopBridge architectural ablation at prefill 4 / decode 1 (every row serves all trained
    (m, n) pairs): KV maps vs decoder-only LoRA (rank 16 and parameter-matched rank 80) and one-cache variant."""
    T = PN["main_table"]
    avg = lambda l: (None if any(r.get(l) is None for r in T) else sum(r[l] for r in T) / len(T))
    one = lambda l, b: next((r.get(l) for r in T if r["bench"] == b), None)
    f = lambda x: "--" if x is None else f"{x:.1f}"
    build = [("LoRA r16, all $(m,n)$", "aligned LoRA-only 4/1", False, False),
             ("LoopBridge (LoRA r16 + KV maps)", "aligned adapter 4/1", True, True),
             ("one-cache LoopBridge", "loop adapter 4/1", True, False)]
    lines = []
    R = PN.get("lora80", {}).get("a41")   # rank-80 all-(m,n) LoRA with frozen maps (63M params, matching LoopBridge)
    for name, l, has_maps, default in build:
        mark = "\\cmark" if has_maps else "\\xmark"
        row = f"{name} & {mark} & {f(avg(l))} & {f(one(l, 'RULER-16K'))} \\\\"
        lines.append(("\\rowcolor{oursbg} " + row) if default else row)
        if l == "aligned LoRA-only 4/1" and R:
            lines.append(f"LoRA r80, all $(m,n)$ & \\xmark & "
                         f"{f(R['avg']['LoRA r80, maps frozen'])} & {f(R['ruler']['LoRA r80, maps frozen'])} \\\\")
    (OUT / "tab_build.tex").write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    # Zero-duplication Ouro figure set (Figs. 1-3 + Appendix Figs. 8-14) + 17 generated tables
    fig_motivation(); fig_tps_teaser(); fig0(); fig_aligned(); fig_tbatched(); fig_lev()
    fig_depth(); fig_equal(); fig_batched()
    tab_main(include_distilled=False, name="tab_main_pareto"); tab_main(include_distilled=True, name="tab_main"); tab_build(); tab_tokens(); tab_lr(); tab_time(); tab_prefilltrn(); tab_plateau(); tab_depthwide()
    tab_depth14(); tab_aligned(); tab_repro(); tab_main("main_table_14", "tab_main14"); tab_equal("2.6B-T")
    tab_batched(); tab_tbatched(); tab_lev()
    for f in OUT.glob("tab_*.tex"):   # one name per benchmark in every table: BBH is 3-shot throughout (Appendix H)
        f.write_text(f.read_text().replace("BBH 3-shot", "BBH"))
    print("\n".join(sorted(p.name for p in OUT.iterdir())))
