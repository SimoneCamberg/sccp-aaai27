#!/usr/bin/env python3
"""Table 1 (camera-ready): Cov., PS, Con., Conv. at 1-alpha = 0.90, no G-AISL.

Rows: raw scores, calibrate-then-hull (+Hull), SCCP with LAC/APS/O-APS as
base score (closure before calibration). Old methods are read from
RESULTS/{ds}_{method}_results.json; the SCCP rows are computed here with
run_cp_all.run_method (and also saved to RESULTS/{ds}_{method}_results.json).
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import json
from pathlib import Path
import run_cp_all as R

ALPHA = 0.1
DATASETS = [("2d_bimodal", "2D Bimodal"), ("gaze", "GAZE"), ("runway", "Runway")]
ROWS = [("lac", "LAC"), ("aps", "APS"), ("oaps", "O-APS"),
        ("lac_hull", "LAC+Hull"), ("aps_hull", "APS+Hull"), ("oaps_hull", "O-APS+Hull"),
        ("fuzzy_lac", "SCCP (LAC)"), ("fuzzy_aps", "SCCP (APS)"), ("fuzzy_oaps", "SCCP (O-APS)")]


def get(ds, m):
    p = R.RESULTS / f"{ds}_{m}_results.json"
    if not p.exists():
        summary = R.run_method(ds, m, R.SEEDS, [ALPHA])
        R.save_results(ds, m, summary)
    return json.loads(p.read_text())[str(ALPHA)]


L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Results at $1-\alpha=0.90$ (mean over 10 seeds; std in the appendix). "
     r"\emph{+Hull}: geodesic hull after calibration (calibrate-then-hull). "
     r"\emph{SCCP (base)}: closure $T$ of the base score's membership before calibration; "
     r"since $L_t(p^\star)=\mathrm{Hull}_G(L_t(p))$, this equals hull-then-recalibrate. "
     r"Bold: smallest PS among methods with Conv.\ $=1$.}",
     r"\label{tab:results}", r"\setlength{\tabcolsep}{1.2mm}", r"\small",
     r"\begin{tabular}{lcccc}", r"\toprule",
     r"\textbf{Method} & \textbf{Cov.} & \textbf{PS $\downarrow$} & \textbf{Con.\ $\uparrow$} & \textbf{Conv.\ $\uparrow$} \\",
     r"\midrule"]
STD = []
for i, (ds, dname) in enumerate(DATASETS):
    vals = {m: get(ds, m) for m, _ in ROWS}
    convex = [m for m in vals if vals[m]["convexity_mean"] > 0.9999]
    best = min(vals[m]["avg_size_mean"] for m in convex)
    L.append(r"\multicolumn{5}{l}{\textit{%s}} \\ \midrule" % dname)
    for m, name in ROWS:
        v = vals[m]
        ps = f"{v['avg_size_mean']:.3f}"
        if m in convex and abs(v["avg_size_mean"] - best) < 5e-4:
            ps = r"\textbf{" + ps + "}"
        L.append(f"{name} & {v['coverage_mean']:.4f} & {ps} & {v['connectivity_mean']:.4f} & {v['convexity_mean']:.4f} \\\\")
        STD.append(f"{ds},{m},{v['coverage_mean']:.4f},{v['coverage_std']:.4f},{v['avg_size_mean']:.3f},{v['avg_size_std']:.3f},{v['connectivity_mean']:.4f},{v['convexity_mean']:.4f}")
    L.append(r"\bottomrule" if i == len(DATASETS) - 1 else r"\midrule")
L += [r"\end{tabular}", r"\end{table}"]
out = R.RESULTS / "table_cp_main_090_v2.tex"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
(R.RESULTS / "table_cp_main_090_v2_with_std.csv").write_text(
    "dataset,method,cov_mean,cov_std,ps_mean,ps_std,con,conv\n" + "\n".join(STD) + "\n")
print(f"[SAVED] {out}")
print("\n".join(STD))
