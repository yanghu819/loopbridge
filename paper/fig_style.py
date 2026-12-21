"""Shared publication-grade Matplotlib visual design system for LoopBridge.

Imported by:
  - ouro/scripts/paper_figs.py
  - paper/make_swe_figs.py
  - inkling/make_figs.py
  - docs/assets/make_teaser.py

Enforces one cohesive palette, typography (Arial / Liberation Sans / DejaVu Sans
with TrueType PDF embedding), spine weight, grid subtlety, and annotation style
across all 19 numbered paper figures (18 matplotlib PDFs + Algorithm 1) and README hero assets.
"""
from __future__ import annotations

import matplotlib as mpl

# ---------------------------------------------------------------------------
# Canonical Color Palette
# ---------------------------------------------------------------------------
# Brand vermilion ramp (monotonic dark -> light as decode depth n decreases 3 -> 2 -> 1)
OURS_DEEP = "#A6330C"   # LB 4/3 (deepest) & high-emphasis accents
OURS_DARK = "#C24112"   # WCAG-AA compliant text color for all orange labels on white
OURS = "#EB6834"        # Primary LoopBridge vermilion (4/2 & hero bars/curves)
OURS_LIGHT = "#F4A582"  # Secondary / r=0 / Stage-1 / LB 4/1 fast-tier ramp

# Baselines & controls
DIST = "#2A78D6"        # Tied-distillation control cobalt
DIST_DARK = "#1D5BB0"   # High-contrast cobalt text
NAT = "#4A4A4A"         # Original 4/4 / primary neutral dark charcoal
NAT_MID = "#767676"     # Original 3/3, 2/2 mid neutral grey
NAT_LIGHT = "#9E9E9E"   # Original 1/1 / subtle baseline neutral grey

# Structural accents
INK = "#1F2933"         # Primary body/title ink
MUTED = "#5C6670"       # Secondary axis/caption text
SPINE = "#4A4A4A"       # Axes spines
GRID = "#EAEAEA"        # Subtle background grid
SOFT_BG = "#F7F8FA"     # Neutral soft card fill
WARM_BG = "#FFF6F1"     # Warm soft card fill (LoopBridge stage)
WARM_BORDER = "#F2C6B4" # Subtle warm border for pill badges
WARN = "#B8332A"        # Negative / U-turn muted crimson
WARN_BG = "#FDF3F2"     # Soft crimson tint for negative callouts

# Clean white halo for direct scatter annotations (zero ugly bordered boxes)
HALO = dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8)
HALO_TIGHT = dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.35)


def apply_paper_style(base_font: float = 8.0) -> None:
    """Apply unified LoopBridge publication rcParams (1 pt in figure == 1 pt in PDF)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": base_font,
        "axes.titlesize": base_font + 0.5,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font,
        "axes.labelcolor": INK,
        "xtick.labelsize": base_font - 0.8,
        "ytick.labelsize": base_font - 0.8,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "legend.fontsize": base_font - 0.8,
        "legend.frameon": False,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "figure.dpi": 220,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def style_axes(ax, grid_axis: str = "both") -> None:
    """Apply consistent clean spine and grid styling to an Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
