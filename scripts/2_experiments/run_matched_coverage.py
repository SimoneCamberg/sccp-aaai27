#!/usr/bin/env python3
"""Matched-coverage comparison (appendix table).

For every method, the miscoverage level alpha' is swept over a grid and the
mean coverage over seeds is linearly interpolated to the target coverage of
the reference method (default: fuzzy) at the nominal alpha (default 0.1).
Reported at the matched point: alpha', coverage, PS, connectivity, convexity.

Scores are computed once per seed and method; only the threshold varies with
alpha', so the sweep is cheap. Hull variants are hulled after thresholding.

Usage:
  python run_matched_coverage.py [--datasets 2d_bimodal gaze runway]
                                 [--methods ...] [--ref fuzzy] [--alpha 0.1]
Output:
  results/camera_ready/matched_coverage_{dataset}.json
  results/camera_ready/table_cp_matched_coverage.tex
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root

import argparse
import json
from pathlib import Path

import numpy as np

import run_cp_all as R

GRID = [round(a, 3) for a in np.arange(0.02, 0.301, 0.01)]
NAMES = {"lac": "LAC", "aps": "APS", "oaps": "O-APS",
         "lac_hull": "LAC+Hull", "aps_hull": "APS+Hull", "oaps_hull": "O-APS+Hull",
         "fuzzy": "Fuzzy", "fuzzy_lac": "SCCP (LAC)", "fuzzy_aps": "SCCP (APS)",
         "fuzzy_oaps": "SCCP (O-APS)"}
DS_NAMES = {"2d_bimodal": "2D Bimodal", "gaze": "GAZE", "runway": "Runway", "wine": "Wine Quality"}


def _scorer_cls(method):
    from non_conformity_scores_source import LAC, APS, FuzzyPathScore
    from oaps_score import OAPSScore
    base = method[: method.index("_hull")] if "_hull" in method else method
    return {"lac": LAC, "aps": APS, "fuzzy": FuzzyPathScore, "oaps": OAPSScore,
            **R.CLOSURE_MAP}[base]


def sweep(dataset, method, seeds, alphas):
    g = R._make_graph(dataset)
    cls = _scorer_cls(method)
    hull_cache, prop_cache = {}, {}

    def hull(s):
        if s not in hull_cache:
            hull_cache[s] = frozenset(R._apply_hull(set(s), g))
        return hull_cache[s]

    def props(s):
        if s not in prop_cache:
            prop_cache[s] = (R._is_connected(set(s), g), R._is_convex(set(s), g))
        return prop_cache[s]

    acc = {a: [] for a in alphas}
    for seed in seeds:
        d = np.load(R.NN_OUTPUT / dataset / f"seed_{seed}" / "predictions.npz", allow_pickle=True)
        yc = d["y_calib"].astype(int); yt = d["y_test"].astype(int)
        cal = np.array([cls(g, R._probs_dict(g, p)).get_score(R._int_to_node(y, g))
                        for p, y in zip(d["probs_calib"], yc)])
        test = [cls(g, R._probs_dict(g, p)).get_all_scores() for p in d["probs_test"]]
        ytn = [R._int_to_node(y, g) for y in yt]
        for a in alphas:
            q = R._calibration_quantile(cal, a)
            cov = ps = cn = cx = 0
            for sc, y in zip(test, ytn):
                s = frozenset(k for k, v in sc.items() if v <= q)
                if method.endswith("_hull"):
                    s = hull(s)
                c1, c2 = props(s)
                cov += y in s; ps += len(s); cn += c1; cx += c2
            n = len(test)
            acc[a].append((cov / n, ps / n, cn / n, cx / n))
    return {a: np.mean(v, axis=0).tolist() for a, v in acc.items()}


def interpolate(res, target):
    grid = sorted(res)
    C = np.array([res[a][0] for a in grid]); o = np.argsort(C, kind="stable")
    Cs = C[o]
    vals = [float(np.interp(target, Cs, np.array([res[a][k] for a in grid])[o])) for k in range(4)]
    return {"alpha": float(np.interp(target, Cs, np.array(grid)[o])),
            "coverage": vals[0], "ps": vals[1], "connectivity": vals[2], "convexity": vals[3],
            "in_grid": bool(Cs[0] <= target <= Cs[-1])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["2d_bimodal", "gaze", "runway"])
    ap.add_argument("--methods", nargs="+",
                    default=["lac", "aps", "oaps", "lac_hull", "aps_hull", "oaps_hull",
                             "fuzzy_lac", "fuzzy_aps", "fuzzy_oaps"])
    ap.add_argument("--ref", default="fuzzy_lac")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seeds", nargs="+", type=int, default=R.SEEDS)
    ap.add_argument("--results", default="results/camera_ready", help="output folder")
    args = ap.parse_args(argv)
    if args.results:
        R.RESULTS = Path(args.results)
    alphas = sorted(set(GRID + [args.alpha]))
    tables = {}
    for ds in args.datasets:
        ref = sweep(ds, args.ref, args.seeds, [args.alpha])[args.alpha]
        target = ref[0]
        rows = {}
        for m in args.methods:
            res = sweep(ds, m, args.seeds, alphas)
            rows[m] = interpolate(res, target)
            print(ds, m, {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[m].items()}, flush=True)
        out = {"dataset": ds, "reference": args.ref, "alpha": args.alpha,
               "target_coverage": target, "rows": rows}
        (R.RESULTS / f"matched_coverage_{ds}.json").write_text(json.dumps(out, indent=1))
        tables[ds] = out
    write_tex(tables)


def write_tex(tables):
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Comparison at matched coverage (mean over 10 seeds). For each method, "
         r"$\alpha'$ is chosen such that its mean empirical coverage equals that of SCCP (LAC) "
         r"at $\alpha=0.1$ (linear interpolation over $\alpha'\in[0.02,0.30]$, step $0.01$). "
         r"Pairs X+Hull / SCCP (X) coincide up to interpolation error; the hull baselines "
         r"need $\alpha'\approx 0.17$--$0.24$ on 2D Bimodal and Runway, SCCP stays at $\alpha'\approx 0.1$.}",
         r"\label{tab:matched}", r"\setlength{\tabcolsep}{1.2mm}", r"\small",
         r"\begin{tabular}{lcccc}", r"\toprule",
         r"\textbf{Method} & $\alpha'$ & \textbf{PS $\downarrow$} & \textbf{Con.\ $\uparrow$} & \textbf{Conv.\ $\uparrow$} \\",
         r"\midrule"]
    keys = list(tables)
    for i, ds in enumerate(keys):
        t = tables[ds]; rows = t["rows"]
        L.append(r"\multicolumn{5}{l}{\textit{%s} (matched coverage %.4f)} \\ \midrule"
                 % (DS_NAMES.get(ds, ds), t["target_coverage"]))
        convex = [m for m in rows if rows[m]["convexity"] > 0.9999]
        best = min(rows[m]["ps"] for m in convex) if convex else None
        for m, r in rows.items():
            ps = f"{r['ps']:.3f}"
            L.append(f"{NAMES.get(m, m)} & {r['alpha']:.3f} & {ps} & {r['connectivity']:.4f} & {r['convexity']:.4f} \\\\")
        L.append(r"\bottomrule" if i == len(keys) - 1 else r"\midrule")
    L += [r"\end{tabular}", r"\end{table}"]
    p = R.RESULTS / "table_cp_matched_coverage.tex"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[SAVED] {p}")


if __name__ == "__main__":
    main()
