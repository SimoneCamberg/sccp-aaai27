#!/usr/bin/env python3
"""GAZE coverage control (appendix): driver-wise split vs. random re-splits.

For each seed, calibration and test data (model outputs) are pooled and
re-split at random 200 times with the same calibration size. Coverage at
alpha = 0.1 is reported for LAC and SCCP (LAC).
Output: results/camera_ready/gaze_coverage_control.json, table_gaze_coverage_control.tex
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import json
from pathlib import Path
import numpy as np
import run_cp_all as R
from non_conformity_scores_source import FuzzyPathScore

OUT = Path("results/camera_ready"); OUT.mkdir(exist_ok=True)
ALPHA, REPS = 0.1, 200
g = R._make_graph("gaze")
nodes = sorted(g.nodes)


def lac_scores(P):
    return 1.0 - P


def sccp_scores(P):
    return np.array([[FuzzyPathScore(g, R._probs_dict(g, p)).get_all_scores()[n] for n in nodes]
                     for p in P])


rng = np.random.default_rng(0)
rows = []
for seed in R.SEEDS:
    d = np.load(R.NN_OUTPUT / "gaze" / f"seed_{seed}" / "predictions.npz", allow_pickle=True)
    yc, yt = d["y_calib"].astype(int), d["y_test"].astype(int)
    P = np.vstack([d["probs_calib"], d["probs_test"]]); Y = np.concatenate([yc, yt])
    nc = len(yc); row = {"seed": seed, "n_cal": nc, "n_test": len(yt)}
    for name, fn in [("lac", lac_scores), ("sccp_lac", sccp_scores)]:
        S = fn(P); s_true = S[np.arange(len(Y)), Y]
        q = R._calibration_quantile(s_true[:nc], ALPHA)
        row[f"{name}_driver"] = float(np.mean(s_true[nc:] <= q))
        covs = []
        for _ in range(REPS):
            idx = rng.permutation(len(Y)); ic, it = idx[:nc], idx[nc:]
            q = R._calibration_quantile(s_true[ic], ALPHA)
            covs.append(np.mean(s_true[it] <= q))
        row[f"{name}_random_mean"] = float(np.mean(covs)); row[f"{name}_random_std"] = float(np.std(covs))
    rows.append(row); print(row, flush=True)
(OUT / "gaze_coverage_control.json").write_text(json.dumps(rows, indent=1))
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{GAZE coverage at $1-\alpha=0.90$ under the driver-wise split used in the paper and under random re-splits of the same model outputs (mean $\pm$ std over 200 re-splits with the same calibration size).}",
     r"\label{tab:gaze_control}", r"\setlength{\tabcolsep}{1.2mm}", r"\small",
     r"\begin{tabular}{rrrcccc}", r"\toprule",
     r" & & & \multicolumn{2}{c}{\textbf{LAC}} & \multicolumn{2}{c}{\textbf{SCCP (LAC)}} \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Seed & $n_{\mathrm{cal}}$ & $n_{\mathrm{test}}$ & driver & random & driver & random \\", r"\midrule"]
for r in rows:
    L.append(f"{r['seed']} & {r['n_cal']} & {r['n_test']} & {r['lac_driver']:.3f} & {r['lac_random_mean']:.3f} $\\pm$ {r['lac_random_std']:.3f} & {r['sccp_lac_driver']:.3f} & {r['sccp_lac_random_mean']:.3f} $\\pm$ {r['sccp_lac_random_std']:.3f} \\\\")
m = lambda k: np.mean([r[k] for r in rows])
L += [r"\midrule", f"Mean & & & {m('lac_driver'):.3f} & {m('lac_random_mean'):.3f} & {m('sccp_lac_driver'):.3f} & {m('sccp_lac_random_mean'):.3f} \\\\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "table_gaze_coverage_control.tex").write_text("\n".join(L) + "\n")
print("[SAVED]", OUT / "table_gaze_coverage_control.tex")
