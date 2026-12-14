#!/usr/bin/env python3
"""Camera-ready figures from results/camera_ready/.

Colour = base score (LAC, APS, O-APS); line style + marker = variant
(raw: dotted/circle, +Hull: dashed/triangle, SCCP: solid/square), so identity
never relies on colour alone.
Outputs (PDF + PNG): plot_ps_vs_conf, plot_appendix_ps, plot_appendix_gaisl
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# AAAI: no Type 3 fonts, all fonts embedded -> TrueType (Type 42)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
import matplotlib.lines as mlines

RES = Path("results/camera_ready")
COLOR = {"lac": "#257de0", "aps": "#f47230", "oaps": "#00b894"}   # validated categorical slots 1-3
BASE_LABEL = {"lac": "LAC", "aps": "APS", "oaps": "O-APS"}
VARIANT = {  # suffix -> (method key fn, label fn, style)
    "raw":  (lambda b: b,            lambda b: BASE_LABEL[b],
             dict(linestyle=":", marker="o", linewidth=1.4, markersize=4.5)),
    "hull": (lambda b: f"{b}_hull",  lambda b: f"{BASE_LABEL[b]}+Hull",
             dict(linestyle="--", marker="^", linewidth=1.4, markersize=5)),
    "sccp": (lambda b: f"fuzzy_{b}", lambda b: f"SCCP ({BASE_LABEL[b]})",
             dict(linestyle="-", marker="s", linewidth=2.0, markersize=4.5)),
}
DS3 = [("2d_bimodal", "2D Bimodal"), ("gaze", "GAZE"), ("runway", "Runway")]
DS4 = [("2d_bimodal", "2D Bimodal"), ("gaze", "GAZE"), ("wine", "Wine Quality"), ("runway", "Runway")]
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND = 13, 11, 10, 10
INK, GRID = "#333333", "#e3e3e3"


def series(ds, m, key):
    d = json.loads((RES / f"{ds}_{m}_results.json").read_text())
    pts = sorted((1 - float(a), v[key]) for a, v in d.items())
    return [p[0] for p in pts], [p[1] for p in pts]


def make(datasets, key, ylabel, fname, width):
    fig, axes = plt.subplots(1, len(datasets), figsize=(width, 3.2))
    for ax, (ds, title) in zip(axes, datasets):
        for vname, (mkey, _, style) in VARIANT.items():
            for b in COLOR:
                xs, ys = series(ds, mkey(b), key)
                ax.plot(xs, ys, color=COLOR[b], **style)
        ax.set_title(title, fontsize=FS_TITLE, color=INK)
        ax.set_xlabel(r"Confidence level $1-\alpha$", fontsize=FS_LABEL, color=INK)
        ax.tick_params(labelsize=FS_TICK, colors=INK)
        ax.grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
    axes[0].set_ylabel(ylabel, fontsize=FS_LABEL, color=INK)
    handles = [mlines.Line2D([], [], color=COLOR[b], label=lab(b), **style)
               for vname, (_, lab, style) in VARIANT.items() for b in COLOR]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=FS_LEGEND,
               frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"{fname}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("saved", fname)


make(DS3, "avg_size_mean", "Average set size", "plot_ps_vs_conf", 12)
make(DS4, "avg_size_mean", "Average set size", "plot_appendix_ps", 15)
make(DS4, "g_aisl_mean_mean", "G-AISL", "plot_appendix_gaisl", 15)
