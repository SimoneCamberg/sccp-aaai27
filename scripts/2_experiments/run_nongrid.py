#!/usr/bin/env python3
"""Non-grid label graphs (appendix): 2D Bimodal model outputs, label graph
replaced by a triangular lattice and a king graph (100 nodes, neither tree
nor grid). All methods at alpha = 0.1, 10 seeds, plus number of T iterations
and closure time per sample with the project implementation.
Output: results/camera_ready/nongrid_results.json, table_nongrid.tex
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import json, time
from pathlib import Path
import numpy as np
import run_cp_all as R
from graph_utils_source import Graph
from closure_scores import ClosureLAC, ClosureAPS, ClosureOAPS
from non_conformity_scores_source import _interval_structure

OUT = Path("results/camera_ready"); OUT.mkdir(exist_ok=True)
ALPHA = 0.1
METHODS = ["lac", "aps", "oaps", "lac_hull", "aps_hull", "oaps_hull",
           "fuzzy_lac", "fuzzy_aps", "fuzzy_oaps"]


class FastGraph(Graph):
    """Generic graph with a geodesic hull computed from the cached intervals."""
    def geodesic_convex_hull(self, node_set):
        nodes, idx, pa, pb, inside = _interval_structure(self)
        cur = np.zeros(len(nodes), bool); cur[[idx[n] for n in node_set]] = True
        while True:
            sel = cur[pa] & cur[pb]
            new = cur | inside[sel].any(axis=0)
            if (new == cur).all():
                return {nodes[i] for i in np.nonzero(cur)[0]}
            cur = new

    def is_geodesically_convex(self, node_set):
        return set(self.geodesic_convex_hull(node_set)) == set(node_set)


def make_graph(kind, n=10):
    g = FastGraph()
    for u in range(n * n):
        g.nodes.add(u); g.adjacency.setdefault(u, set())
    def add(a, b): g.adjacency[a].add(b); g.adjacency[b].add(a)
    for i in range(n):
        for j in range(n):
            u = i * n + j
            if j + 1 < n: add(u, u + 1)
            if i + 1 < n: add(u, u + n)
            if kind in ("triangular", "king") and i + 1 < n and j + 1 < n: add(u, u + n + 1)
            if kind == "king" and i + 1 < n and j > 0: add(u, u + n - 1)
    return g


import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--workers", type=int, default=1)
args = ap.parse_args()
PART = OUT / "_nongrid"; PART.mkdir(exist_ok=True)
KINDS = ["triangular", "king"]
graphs = {k: make_graph(k) for k in KINDS}
jobs = [(k, s) for k in KINDS for s in R.SEEDS if not (PART / f"{k}_{s}.json").exists()]
for kind, seed in jobs[args.worker::args.workers]:
    g = graphs[kind]
    d = np.load(R.NN_OUTPUT / "2d_bimodal" / f"seed_{seed}" / "predictions.npz", allow_pickle=True)
    yc, yt = d["y_calib"].astype(int), d["y_test"].astype(int)
    rec = {"metrics": {}, "iters": [], "times": []}
    for m in METHODS:
        cs = R._nc_scores_calib(m, g, d["probs_calib"], yc)
        q = R._calibration_quantile(cs, ALPHA)
        sets = R._predict_sets_test(m, g, d["probs_test"], q)
        met = R.evaluate_all_metrics(sets, yt, g, ALPHA)
        rec["metrics"][m] = [met["coverage"], met["avg_size"], met["connectivity"], met["convexity"]]
    for p in d["probs_test"]:
        pd = R._probs_dict(g, p)
        for cls in (ClosureLAC, ClosureAPS, ClosureOAPS):
            t0 = time.perf_counter(); c = cls(g, pd); rec["times"].append(time.perf_counter() - t0)
            rec["iters"].append(int(c.n_iter))
    (PART / f"{kind}_{seed}.json").write_text(json.dumps(rec))
    print(kind, seed, "done", flush=True)
if not all((PART / f"{k}_{s}.json").exists() for k in KINDS for s in R.SEEDS):
    raise SystemExit(0)
out = {}
for kind in KINDS:
    g = graphs[kind]
    recs = [json.loads((PART / f"{kind}_{s}.json").read_text()) for s in R.SEEDS]
    res = {m: [r["metrics"][m] for r in recs] for m in METHODS}
    iters = sum((r["iters"] for r in recs), []); times = sum((r["times"] for r in recs), [])
    vals, cnt = np.unique(iters, return_counts=True)
    out[kind] = {"nodes": len(g.nodes), "edges": sum(len(v) for v in g.adjacency.values()) // 2,
                 "mean": {m: np.mean(res[m], axis=0).tolist() for m in METHODS},
                 "std": {m: np.std(res[m], axis=0).tolist() for m in METHODS},
                 "iterations": {int(v): int(c) for v, c in zip(vals, cnt)},
                 "closure_ms_mean": 1000 * float(np.mean(times)), "closure_ms_max": 1000 * float(np.max(times))}
(OUT / "nongrid_results.json").write_text(json.dumps(out, indent=1))

NAMES = {"lac": "LAC", "aps": "APS", "oaps": "O-APS", "lac_hull": "LAC+Hull", "aps_hull": "APS+Hull",
         "oaps_hull": "O-APS+Hull", "fuzzy_lac": "SCCP (LAC)", "fuzzy_aps": "SCCP (APS)", "fuzzy_oaps": "SCCP (O-APS)"}
tri, king = out["triangular"], out["king"]
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Label graphs that are neither trees nor grids: the 2D Bimodal model outputs with the label graph replaced by a triangular lattice (%d edges) and a king graph (%d edges), $1-\alpha=0.90$, mean over 10 seeds. %s Mean time of the closure per sample: %.1f\,ms (triangular) and %.1f\,ms (king), with the generic implementation.}"
     % (tri["edges"], king["edges"],
        ("In all %d closures per graph (three base scores, %d test samples), a single iteration of $T$ reached the fixed point." % (sum(tri["iterations"].values()), sum(tri["iterations"].values()) // 3))
        if set(tri["iterations"]) == {1} and set(king["iterations"]) == {1}
        else "Iterations of $T$ until the fixed point: triangular %s, king %s." % (tri["iterations"], king["iterations"]),
        tri["closure_ms_mean"], king["closure_ms_mean"]),
     r"\label{tab:nongrid}", r"\setlength{\tabcolsep}{1.3mm}", r"\small",
     r"\begin{tabular}{l cccc @{\hspace{4mm}} cccc}", r"\toprule",
     r" & \multicolumn{4}{c}{\textit{Triangular lattice}} & \multicolumn{4}{c}{\textit{King graph}} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
     r"\textbf{Method} & Cov. & PS $\downarrow$ & Con.\ $\uparrow$ & Conv.\ $\uparrow$ & Cov. & PS $\downarrow$ & Con.\ $\uparrow$ & Conv.\ $\uparrow$ \\", r"\midrule"]
for i, m in enumerate(METHODS):
    a, b = tri["mean"][m], king["mean"][m]
    L.append(f"{NAMES[m]} & {a[0]:.3f} & {a[1]:.3f} & {a[2]:.2f} & {a[3]:.2f} & {b[0]:.3f} & {b[1]:.3f} & {b[2]:.2f} & {b[3]:.2f} \\\\")
    if i in (2, 5): L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / "table_nongrid.tex").write_text("\n".join(L) + "\n")
print("[SAVED]", OUT / "table_nongrid.tex", out["triangular"]["iterations"], out["king"]["iterations"])
