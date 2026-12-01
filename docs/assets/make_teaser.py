"""Generate light & dark horizontal 1x2 README hero charts matching Figure 1 of the paper directly from archived JSONs:
  (a) Ouro-2.6B 11-Benchmark Average across all 16 (m, n) prefill/decode pairs + Overall TPS under n=1..4,
  (b) 10x scale-up to 26.4B Thinking Machines Inkling-2 (TML-d24-varloop, Official top_p=1.0 avg@4 + 1xB300 decode).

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
        bg="#FFFFFF", ours="#EB6834", dist="#2A78D6", nat="#4D4D4D", nat_light="#9A9A9A",
        ink="#1A1A1A", spine="#4D4D4D", grid="#EDEDED", pill="#FFFFFF", teal="#1D5C63",
        m_cols=["#FBD8C8", "#F7AC88", "#F1824F", "#EB6834"],
        m_edge=["#D49A7E", "#D67E56", "#C85C2D", "#B54417"],
    ),
    "dark": dict(
        out="teaser_horizontal_dark.png",
        bg="#0D1117", ours="#F27A49", dist="#60A5FA", nat="#CBD5E1", nat_light="#64748B",
        ink="#F8FAFC", spine="#475569", grid="#1E293B", pill="#0D1117", teal="#5EEAD4",
        m_cols=["#4A2A1E", "#7C3D24", "#B85328", "#F27A49"],
        m_edge=["#6B3D2C", "#9E5233", "#D96A3B", "#FFA07A"],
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
    avg_cell = {f"native{n}": float(np.mean([r[f"native{n}"] for r in rows])) for n in range(1, 5)}
    for m in range(1, 5):
        for n in range(1, 5):
            avg_cell[f"a{m}{n}"] = float(np.mean([r[f"a{m}{n}"] for r in rows]))

    def e2e_tps(cond):
        rs = [_time(t, cond) for t in TIMED]
        return sum(r["out_tokens"] for r in rs) / sum(r["total_s"] for r in rs)

    tps_n = {n: e2e_tps(f"native{n}st") for n in range(1, 5)}
    tps_base = tps_n[4]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.35), gridspec_kw=dict(width_ratios=[1.05, 1.05], wspace=0.25))

    # --- Panel (a): Ouro-2.6B Clean Paired Original n/n vs LoopBridge 4/n (sub-native n in {1, 2}) ---
    xs = np.arange(1, 3)
    bw = 0.32
    orig_vals = [avg_cell[f"native{n}"] for n in (1, 2)]
    lb_vals = [avg_cell[f"a4{n}"] for n in (1, 2)]
    ceil_44 = avg_cell["native4"]

    def wall_spd(cond):
        rs_b = [_time(t, "native4st") for t in TIMED]
        rs_c = [_time(t, cond) for t in TIMED]
        return sum(r["total_s"] for r in rs_b) / sum(r["total_s"] for r in rs_c)

    lb_tps_spd = {n: e2e_tps(f"a4x{n}pm") / tps_base for n in (1, 2)}
    lb_wall_spd = {n: wall_spd(f"a4x{n}pm") for n in (1, 2)}

    ax0.axhline(ceil_44, color=c["nat"], lw=1.35, ls=":", zorder=2)
    ax0.text(0.46, ceil_44 + 2.4, f"Original 4/4 ceiling ({ceil_44:.1f}%, 1.0×)",
             ha="left", va="bottom", fontsize=7.0, color=c["nat"], fontweight="bold")

    ax0.bar(xs - bw / 2, orig_vals, width=bw * 0.90, color=c["nat_light"], edgecolor=c["bg"], lw=0.6, zorder=3, label="Original n/n (tied)")
    ax0.bar(xs + bw / 2, lb_vals, width=bw * 0.90, color=c["ours"], edgecolor=c["bg"], lw=0.6, zorder=3, label="LoopBridge 4/n (ours)")

    for i, n in enumerate((1, 2)):
        ov, lv = orig_vals[i], lb_vals[i]
        ax0.text(xs[i] - bw / 2, ov - 2.6, f"{ov:.1f}", ha="center", va="top", fontsize=7.4, color="white", fontweight="bold", zorder=5)
        ax0.text(xs[i] + bw / 2, lv - 2.6, f"{lv:.1f}", ha="center", va="top", fontsize=7.4, color="white", fontweight="bold", zorder=5)
        diff = lv - ov
        y_lab = max(lv + 2.0, ceil_44 + 2.4) if n == 2 else lv + 2.0
        ax0.text(xs[i] + bw / 2, y_lab, f"+{diff:.1f}", ha="center", va="bottom", fontsize=8.4, color=c["ours"], fontweight="bold", zorder=6)

    ax0.set_xticks(xs)
    ax0.set_xticklabels([f"n = {n} decode\n({lb_tps_spd[n]:.1f}× tok/s · {lb_wall_spd[n]:.1f}× wall)" for n in (1, 2)], fontsize=7.6, linespacing=1.2)
    ax0.tick_params(axis="x", length=0, pad=4.0, colors=c["ink"])
    ax0.set_xlim(0.40, 2.60); ax0.set_ylim(0, 88.5); ax0.set_yticks([0, 20, 40, 60, 80])
    ax0.set_ylabel("11-bench avg (%)", fontsize=8.2, color=c["ink"])
    ax0.set_title("(a) Ouro-2.6B: 11-Benchmark Average (m=4 prefill)", fontsize=8.8, color=c["ink"], fontweight="bold", loc="left", pad=18.0)
    ax0.grid(axis="y", color=c["grid"], lw=0.6); ax0.set_axisbelow(True)
    ax0.tick_params(axis="y", labelsize=7.5)

    leg0 = ax0.legend(loc="upper center", bbox_to_anchor=(0.50, 1.135), ncol=2, fontsize=7.4,
                      handlelength=1.2, columnspacing=1.2, handletextpad=0.35, frameon=False)
    for t in leg0.get_texts():
        t.set_color(c["ink"])

    # --- Panel (b): 26.4B Inkling-2 (Official top_p=1.0 avg@4 + isolated 1xB300 128K B=4 decode) ---
    nat = INKL["nat"]
    lb = INKL["lb"][1:]  # Shifted sub-native frontier: 4/2 (+LoRA) & 4/1 (+LoRA)
    nx, ny = [p[0] for p in nat], [p[1] for p in nat]
    lx, ly = [p[0] for p in lb], [p[1] for p in lb]

    ax1.plot(nx, ny, "--", color=c["nat_light"], lw=1.35, zorder=1)
    ax1.scatter(nx, ny, s=36, color=c["nat"], edgecolor=c["bg"], lw=0.6, zorder=3, label="Original n/n (tied)")
    ax1.axhline(ny[0], color=c["nat_light"], lw=0.7, ls=":", alpha=0.75, zorder=0)

    nat_offs = {"4/4": (0, -12.0), "3/3": (0, 7.5), "2/2": (-9, -11.5), "1/1": (-8, -1.5)}
    for x, y, lab in nat:
        ox, oy = nat_offs[lab]
        ax1.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=7.4, color=c["nat"],
                     ha="right" if lab == "1/1" else "center")

    ax1.plot(lx, ly, "-", color=c["ours"], lw=1.95, zorder=3)
    ax1.scatter(lx, ly, marker="s", s=44, color=c["ours"], edgecolor=c["bg"], lw=0.6, zorder=5, label="LoopBridge 4/n (+LoRA)")

    ax1.annotate("", xy=(lx[0], ly[0] - 2.0), xytext=(nx[2], ny[2] + 2.0),
                 arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)
    ax1.annotate("", xy=(lx[1], ly[1] - 2.2), xytext=(nx[3], ny[3] + 2.2),
                 arrowprops=dict(arrowstyle="-|>", color=c["ours"], lw=1.1, mutation_scale=8.5), zorder=4)

    ax1.annotate(
        f"4/2 (+LoRA): {ly[0]:.1f}%\n(+{ly[0] - ny[2]:.1f}* vs 2/2, {lx[0]:.2f}×)",
        (lx[0], ly[0]), xytext=(14, 11.0), textcoords="offset points",
        fontsize=7.0, color=c["ours"], fontweight="bold", ha="left", va="bottom", linespacing=1.12,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.90, pad=0.25),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.55, shrinkA=0, shrinkB=3.0),
        zorder=6,
    )
    ax1.annotate(
        f"4/1 (+LoRA): {ly[1]:.1f}%\n(+{ly[1] - ny[3]:.1f}* vs 1/1, {lx[1]:.2f}×)",
        (lx[1], ly[1]), xytext=(8, 12.0), textcoords="offset points",
        fontsize=6.8, color=c["ours"], fontweight="bold", ha="left", va="bottom", linespacing=1.12,
        bbox=dict(facecolor=c["bg"], edgecolor="none", alpha=0.92, pad=0.25),
        arrowprops=dict(arrowstyle="-", color=c["ours"], lw=0.55, shrinkA=0, shrinkB=3.0),
        zorder=6,
    )

    ax1.set_title("(b) 26.4B Inkling-2 (Official top_p=1.0, avg@4)", fontsize=8.8, color=c["ink"], fontweight="bold", loc="left", pad=8.0)
    ax1.set_xlabel("128K B=4 decode speedup vs. Original 4/4 (1× B300)", fontsize=7.8, color=c["ink"], labelpad=4.0)
    ax1.set_ylabel("3-bench avg (%)", fontsize=8.2, color=c["ink"])
    ax1.set_xlim(0.88, 3.68); ax1.set_ylim(31.0, 93.0)
    ax1.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_xticklabels(["1.0×", "1.5×", "2.0×", "2.5×", "3.0×"])
    ax1.set_yticks([40, 50, 60, 70, 80])
    ax1.grid(color=c["grid"], lw=0.6); ax1.set_axisbelow(True)
    ax1.tick_params(labelsize=7.5)
    leg1 = ax1.legend(loc="lower left", fontsize=7.2, handlelength=1.4, handletextpad=0.4, labelspacing=0.35, frameon=False)
    for t in leg1.get_texts():
        t.set_color(c["ink"])

    fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.22, wspace=0.22)
    out = OUT_DIR / c["out"]
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08, facecolor=c["bg"])
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    for t in ("light", "dark"):
        draw(t)
