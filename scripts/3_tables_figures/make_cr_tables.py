#!/usr/bin/env python3
"""Camera-ready tables from results/camera_ready/: main Table 1 (table*), full appendix
table with std (incl. corrected G-AISL), runtime table."""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import json
from pathlib import Path

RES = Path("results/camera_ready")
A = "0.1"
DS = [("2d_bimodal", "2D Bimodal"), ("gaze", "GAZE"), ("runway", "Runway")]
DS_ALL = [("2d_bimodal", "2D Bimodal"), ("gaze", "GAZE"), ("wine", "Wine Quality"), ("runway", "Runway")]
M = [("lac", "LAC"), ("aps", "APS"), ("oaps", "O-APS"),
     ("lac_hull", "LAC+Hull"), ("aps_hull", "APS+Hull"), ("oaps_hull", "O-APS+Hull"),
     ("fuzzy_lac", "SCCP (LAC)"), ("fuzzy_aps", "SCCP (APS)"), ("fuzzy_oaps", "SCCP (O-APS)")]
GROUP_END = {"oaps", "oaps_hull"}


def get(ds, m):
    return json.loads((RES / f"{ds}_{m}_results.json").read_text())[A]


def best_ps(ds):
    vals = [get(ds, m)["avg_size_mean"] for m, _ in M if get(ds, m)["convexity_mean"] > 0.9999]
    return min(vals)


# ── main Table 1 ─────────────────────────────────────────────────────────────
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Results at $1-\alpha=0.90$ (mean over 10 seeds; standard deviations in App.~\ref{app:results}). +Hull: geodesic hull after calibration. SCCP (base): closure of the base score before calibration, which equals hull-then-recalibrate (Prop.~\ref{prop:levelset-main}). Con.\ and Conv.: fractions of connected and geodesically convex sets. Bold: smallest PS among convex methods.}",
     r"\label{tab:results}", r"\setlength{\tabcolsep}{1.3mm}", r"\small",
     r"\begin{tabular}{l cccc @{\hspace{4mm}} cccc @{\hspace{4mm}} cccc}", r"\toprule",
     " & " + " & ".join(r"\multicolumn{4}{c}{\textit{%s}}" % n for _, n in DS) + r" \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
     r"\textbf{Method}" + r" & Cov. & PS $\downarrow$ & Con.\ $\uparrow$ & Conv.\ $\uparrow$" * 3 + r" \\", r"\midrule"]
for m, name in M:
    cells = []
    for ds, _ in DS:
        v = get(ds, m); ps = f"{v['avg_size_mean']:.3f}"
        if v["convexity_mean"] > 0.9999 and abs(v["avg_size_mean"] - best_ps(ds)) < 5e-4:
            ps = r"\textbf{" + ps + "}"
        cells += [f"{v['coverage_mean']:.3f}", ps, f"{v['connectivity_mean']:.2f}", f"{v['convexity_mean']:.2f}"]
    L.append(name + " & " + " & ".join(cells) + r" \\")
    if m in GROUP_END: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(RES / "table1_main.tex").write_text("\n".join(L) + "\n")

# ── full appendix table with std ─────────────────────────────────────────────
pm = lambda v, k, d: f"{v[k+'_mean']:.{d}f} $\\pm$ {v[k+'_std']:.{d}f}"
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Results at $1-\alpha=0.90$ (mean $\pm$ std over 10 seeds). G-AISL counts an empty set as a miss at distance $\mathrm{diam}(G)$; it ignores structural coherence and is only comparable among methods with Conv.\ $=1$. Bold: smallest PS among convex methods.}",
     r"\label{tab:app_results_full}", r"\small",
     r"\begin{tabular}{lccccc}", r"\toprule",
     r"\textbf{Method} & \textbf{Cov.} & \textbf{PS $\downarrow$} & \textbf{Con.\ $\uparrow$} & \textbf{Conv.\ $\uparrow$} & \textbf{G-AISL $\downarrow$} \\", r"\midrule"]
for i, (ds, dname) in enumerate(DS_ALL):
    L.append(r"\multicolumn{6}{l}{\textit{%s}} \\ \midrule" % dname)
    b = best_ps(ds)
    for m, name in M:
        v = get(ds, m); ps = pm(v, "avg_size", 3)
        if v["convexity_mean"] > 0.9999 and abs(v["avg_size_mean"] - b) < 5e-4:
            ps = r"\textbf{" + ps + "}"
        L.append(f"{name} & {pm(v,'coverage',3)} & {ps} & {pm(v,'connectivity',2)} & {pm(v,'convexity',2)} & {pm(v,'g_aisl_mean',3)} \\\\")
    L.append(r"\bottomrule" if i == len(DS_ALL) - 1 else r"\midrule")
L += [r"\end{tabular}", r"\end{table*}"]
(RES / "table_app_results_full.tex").write_text("\n".join(L) + "\n")

# ── runtime table ────────────────────────────────────────────────────────────
L = [r"\begin{table}[t]", r"\centering", r"\small",
     r"\caption{Runtime in seconds per seed (calibration and test, $1-\alpha=0.90$, mean over 10 seeds).}",
     r"\label{tab:app_runtime}", r"\setlength{\tabcolsep}{1.2mm}",
     r"\begin{tabular}{lcccc}", r"\toprule",
     r"\textbf{Method} & \textbf{\textsc{2D Bimodal}} & \textbf{\textsc{GAZE}} & \textbf{\textsc{Wine}} & \textbf{\textsc{Runway}} \\", r"\midrule"]
for m, name in M:
    L.append(name + " & " + " & ".join(f"{get(ds, m)['runtime_s_mean']:.2f}" for ds, _ in DS_ALL) + r" \\")
    if m in GROUP_END: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(RES / "table_app_runtime.tex").write_text("\n".join(L) + "\n")
print("saved table1_main.tex, table_app_results_full.tex, table_app_runtime.tex")
for ds, _ in DS_ALL:
    print(ds, " | ".join(f"{m}:{get(ds,m)['coverage_mean']:.3f}/{get(ds,m)['avg_size_mean']:.3f}/{get(ds,m)['g_aisl_mean_mean']:.2f}/{get(ds,m)['runtime_s_mean']:.2f}" for m, _ in M))
