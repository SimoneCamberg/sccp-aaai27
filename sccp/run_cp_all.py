#!/usr/bin/env python3
"""
Phase 2: Run conformal prediction experiments for all datasets & methods.

Methods evaluated
-----------------
  LAC           – Least Ambiguous Classifier (1 - p(y))
  APS           – Adaptive Prediction Sets (cumulative sorted prob)
  LAC+Hull      – LAC threshold, then geodesic convex-hull closure
  APS+Hull      – APS threshold, then geodesic convex-hull closure
  Fuzzy         – FuzzyPathScore (structure-aware max-min path score)
  O-APS         – Ordered APS / greedy graph-expansion score
  O-APS+Hull    – O-APS + geodesic convex-hull closure
  Fuzzy-LAC     – closure T* of the LAC membership (= Fuzzy, iterated to the fixed point)
  Fuzzy-APS     – closure T* of the APS membership (= APS hull-then-recalibrate)
  Fuzzy-O-APS   – closure T* of the O-APS membership (= O-APS hull-then-recalibrate)

Metrics
-------
  coverage      – empirical marginal coverage
  avg_size      – average prediction-set size
  convexity     – fraction of convex prediction sets
  connectivity  – fraction of connected prediction sets
  g_aisl        – Graph-Adapted Interval Score Loss
  runtime_s     – wall-clock time for calibration+prediction (seconds)

Calibration quantile
  q̂_alpha = quantile_{ceil((n+1)(1-alpha))/n}  of calibration scores

Output
------
  RESULTS/SCORES/{dataset}/{method}/seed_{k}.npz
  RESULTS/{dataset}_{method}_results.json
  RESULTS/summary_all.json
  RESULTS/summary_all.tex

Usage
-----
  python run_cp_all.py [--datasets 2d_bimodal gaze wine runway]
                       [--methods lac aps lac_hull aps_hull fuzzy oaps oaps_hull]
                       [--alphas 0.05 0.10 0.20]
                       [--seeds 42 43 ... 51]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# ─────────────────────────── constants ────────────────────────────────────────
SEEDS   = list(range(42, 52))
ALPHAS  = [0.40, 0.30, 0.20, 0.15, 0.10, 0.05, 0.01]   # 1-α = 0.60…0.99
METHODS = ["lac", "aps", "lac_hull", "aps_hull",
           "fuzzy",
           "oaps", "oaps_hull",
           "fuzzy_lac", "fuzzy_aps", "fuzzy_oaps"]
# fuzzy_lac / fuzzy_aps / fuzzy_oaps: closure T* applied to the membership
# 1 - s_base of the base score (see closure_scores.py).
# Note: "fuzzy_iter" maps to FuzzyIterScore (iterated fixed-point).
# They are intentionally excluded from the default run because FuzzyPathScore
# (fuzzy) already produces convex prediction sets on our graph families;
# see FuzzyIterScore docstring in non_conformity_scores_source.py.

from closure_scores import ClosureLAC, ClosureAPS, ClosureOAPS
CLOSURE_MAP = {"fuzzy_lac": ClosureLAC, "fuzzy_aps": ClosureAPS,
               "fuzzy_oaps": ClosureOAPS}

NN_OUTPUT = Path("nn_output")
RESULTS   = Path("results/run_cp_all")

# ─────────────────────────── graph factory ────────────────────────────────────
def _make_graph(dataset: str):
    from graph_utils_source import (
        OrdinalGraph, GridGraph, FlatGridGraph, GazeGraph,
    )
    if dataset == "2d_bimodal":
        return GridGraph((10, 10))
    if dataset == "gaze":
        return GazeGraph()
    if dataset == "wine":
        return OrdinalGraph(6)          # quality classes 0-5 (LabelEncoder: 3-8 → 0-5)
    if dataset == "runway":
        return FlatGridGraph((3, 5))
    raise ValueError(f"Unknown dataset: {dataset}")


def _n_classes(dataset: str) -> int:
    return {
        "2d_bimodal": 100,
        "gaze": 8, "wine": 6, "runway": 15,
    }[dataset]


# ─────────────────────────── helpers ──────────────────────────────────────────
def _probs_dict(graph, prob_row: np.ndarray) -> dict:
    """Map probability array → {node: prob} using sorted node ordering."""
    nodes = sorted(graph.nodes)
    # For GridGraph, nodes are (row,col) tuples sorted lexicographically.
    # For other graphs, nodes are integers.
    return {n: float(prob_row[i]) for i, n in enumerate(nodes)}


def _calibration_quantile(scores: np.ndarray, alpha: float) -> float:
    """Standard split-conformal quantile: ceil((n+1)(1-alpha))/n."""
    n  = len(scores)
    lv = np.ceil((n + 1) * (1 - alpha)) / n
    lv = min(lv, 1.0)                            # clamp to valid quantile
    return float(np.quantile(scores, lv))


def _int_to_node(y: int, graph):
    """Convert integer class index to the corresponding graph node.

    GridGraph uses (row, col) tuples; everything else uses integers.
    """
    from graph_utils_source import GridGraph
    if isinstance(graph, GridGraph):
        _, n_cols = graph.shape
        return (int(y) // n_cols, int(y) % n_cols)
    return int(y)


_HULL_CACHE: dict = {}


def _apply_hull(pred_set: set, graph) -> set:
    """Expand prediction set to its geodesic convex hull (memoised per graph)."""
    if not pred_set:
        return pred_set
    key = (id(graph), frozenset(pred_set))
    if key not in _HULL_CACHE:
        # geodesic_convex_hull is a method on all Graph subclasses
        _HULL_CACHE[key] = frozenset(graph.geodesic_convex_hull(pred_set))
    return set(_HULL_CACHE[key])


# ─────────────────────────── metrics ──────────────────────────────────────────
def _is_connected(pred_set: set, graph) -> bool:
    if len(pred_set) <= 1:
        return True
    nodes = set(pred_set)
    start = next(iter(nodes))
    frontier = {start}
    visited  = {start}
    while frontier:
        nxt = set()
        for u in frontier:
            for v in graph.get_neighbors(u):
                if v in nodes and v not in visited:
                    visited.add(v)
                    nxt.add(v)
        frontier = nxt
    return visited == nodes


def _is_convex(pred_set: set, graph) -> bool:
    """True iff pred_set equals its own geodesic convex hull."""
    if len(pred_set) <= 1:
        return True
    return _apply_hull(pred_set, graph) == set(pred_set)


_DIAM_CACHE: dict = {}


def _diameter(graph) -> int:
    key = id(graph)
    if key not in _DIAM_CACHE:
        _DIAM_CACHE[key] = max(max(graph.all_shortest_path_lengths(u).values())
                               for u in graph.nodes)
    return _DIAM_CACHE[key]


def _g_aisl(pred_set: set, y_true, graph, alpha: float) -> float:
    """Graph-Adapted Interval Score Loss (G-AISL).

    G-AISL(C, y) = |C| + (2/alpha) * d_G(y, C)

    where d_G(y, C) = min_{c in C} d_G(y, c) is the shortest-path distance
    from the true label y to the nearest node in the prediction set C.
    d_G(y, C) = 0 iff y in C (perfect hit); an empty set counts as a miss
    at distance diam(G).
    """
    size = len(pred_set)
    if y_true in pred_set:
        dist = 0
    elif not pred_set:
        # empty set: a miss at the largest possible distance (graph diameter)
        dist = _diameter(graph)
    else:
        all_dists = graph.all_shortest_path_lengths(y_true)
        dist = min(all_dists.get(c, float("inf")) for c in pred_set)
    return float(size + (2.0 / alpha) * dist)


def evaluate_all_metrics(pred_sets: list[set], y_test: np.ndarray,
                         graph, alpha: float) -> dict:
    n        = len(y_test)
    y_nodes  = [_int_to_node(y_test[i], graph) for i in range(n)]
    cov     = sum(y_nodes[i] in pred_sets[i] for i in range(n)) / n
    sizes   = [len(s) for s in pred_sets]
    convex  = [_is_convex(s, graph) for s in pred_sets]
    connex  = [_is_connected(s, graph) for s in pred_sets]
    gaisls  = [_g_aisl(pred_sets[i], y_nodes[i], graph, alpha) for i in range(n)]
    return {
        "coverage":     float(cov),
        "avg_size":     float(np.mean(sizes)),
        "std_size":     float(np.std(sizes)),
        "convexity":    float(np.mean(convex)),
        "connectivity": float(np.mean(connex)),
        "g_aisl_mean":  float(np.mean(gaisls)),
        "g_aisl_std":   float(np.std(gaisls)),
    }


# ─────────────────────────── NC score computation ─────────────────────────────
def _nc_scores_calib(method: str, graph, probs_calib: np.ndarray,
                     y_calib: np.ndarray) -> np.ndarray:
    """Compute calibration non-conformity scores (one per sample)."""
    from non_conformity_scores_source import LAC, APS, FuzzyPathScore

    scores = np.empty(len(y_calib))
    nodes  = sorted(graph.nodes)

    from oaps_score import OAPSScore

    for i, y_true in enumerate(y_calib):
        pd = _probs_dict(graph, probs_calib[i])
        node_true = _int_to_node(y_true, graph)

        if method in ("lac", "lac_hull"):
            scorer = LAC(graph, pd)
            scores[i] = scorer.get_score(node_true)

        elif method in ("aps", "aps_hull"):
            scorer = APS(graph, pd)
            scores[i] = scorer.get_score(node_true)

        elif method == "fuzzy":
            scorer = FuzzyPathScore(graph, pd)
            scores[i] = scorer.get_score(node_true)

        elif method == "fuzzy_iter":
            from non_conformity_scores_source import FuzzyIterScore
            scorer = FuzzyIterScore(graph, pd)
            scores[i] = scorer.get_score(node_true)

        elif method in ("oaps", "oaps_hull"):
            scorer = OAPSScore(graph, pd)
            scores[i] = scorer.get_score(node_true)

        elif method in CLOSURE_MAP:
            scorer = CLOSURE_MAP[method](graph, pd)
            scores[i] = scorer.get_score(node_true)

        else:
            raise ValueError(f"Unknown method: {method}")

    return scores


def _predict_sets_test(method: str, graph,
                       probs_test: np.ndarray,
                       quantile: float) -> list[set]:
    """Compute prediction sets for all test samples."""
    from non_conformity_scores_source import LAC, APS, FuzzyPathScore

    apply_hull = method.endswith("_hull")
    pred_sets  = []

    base = method.rstrip("_hull")
    if "_hull" in method:
        base = method[: method.index("_hull")]

    from oaps_score import OAPSScore
    from non_conformity_scores_source import FuzzyIterScore
    SCORER_MAP = {
        "lac": LAC, "aps": APS,
        "fuzzy": FuzzyPathScore, "fuzzy_iter": FuzzyIterScore,
        "oaps": OAPSScore,
        **CLOSURE_MAP,
    }
    scorer_cls = SCORER_MAP[base]

    for i in range(len(probs_test)):
        pd      = _probs_dict(graph, probs_test[i])
        scorer  = scorer_cls(graph, pd)
        all_sc  = scorer.get_all_scores()
        ps      = {y for y, s in all_sc.items() if s <= quantile}
        if apply_hull:
            ps = _apply_hull(ps, graph)
        pred_sets.append(ps)

    return pred_sets


# ─────────────────────────── per-seed runner ──────────────────────────────────
def run_seed(dataset: str, method: str, seed: int,
             alpha: float, graph) -> dict | None:
    npz_in  = NN_OUTPUT / dataset / f"seed_{seed}" / "predictions.npz"
    if not npz_in.exists():
        print(f"    [MISSING] {npz_in}")
        return None

    data       = np.load(npz_in, allow_pickle=True)
    probs_ca   = data["probs_calib"]
    y_ca       = data["y_calib"].astype(int)
    probs_te   = data["probs_test"]
    y_te       = data["y_test"].astype(int)

    t0 = time.perf_counter()

    # ── calibration ──────────────────────────────────────────────────────────
    cal_scores = _nc_scores_calib(method, graph, probs_ca, y_ca)
    q_hat      = _calibration_quantile(cal_scores, alpha)

    # ── prediction sets ───────────────────────────────────────────────────────
    pred_sets = _predict_sets_test(method, graph, probs_te, q_hat)
    runtime   = time.perf_counter() - t0

    # ── save calibration scores ───────────────────────────────────────────────
    score_dir = RESULTS / "SCORES" / dataset / method
    score_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        score_dir / f"seed_{seed}.npz",
        cal_scores=cal_scores,
        q_hat=np.array([q_hat]),
        alpha=np.array([alpha]),
    )

    # ── metrics ───────────────────────────────────────────────────────────────
    metrics = evaluate_all_metrics(pred_sets, y_te, graph, alpha)
    metrics["runtime_s"]   = round(runtime, 4)
    metrics["q_hat"]       = round(q_hat, 6)
    metrics["n_calib"]     = len(y_ca)
    metrics["n_test"]      = len(y_te)
    metrics["test_accuracy"] = float(data["test_accuracy"][0])

    return metrics


# ─────────────────────────── per-(dataset × method) runner ────────────────────
def run_method(dataset: str, method: str,
               seeds: list[int], alphas: list[float]) -> dict:
    """Run one (dataset, method) pair over all seeds and alpha levels."""
    graph = _make_graph(dataset)

    agg: dict[float, list[dict]] = {a: [] for a in alphas}

    for seed in seeds:
        for alpha in alphas:
            m = run_seed(dataset, method, seed, alpha, graph)
            if m is not None:
                m["seed"]  = seed
                m["alpha"] = alpha
                agg[alpha].append(m)

    # ── aggregate ─────────────────────────────────────────────────────────────
    summary: dict[float, dict] = {}
    METRIC_KEYS = [
        "coverage", "avg_size", "std_size", "convexity",
        "connectivity", "g_aisl_mean", "runtime_s",
    ]
    for alpha, trial_list in agg.items():
        if not trial_list:
            continue
        s: dict = {"n_trials": len(trial_list), "alpha": alpha}
        for k in METRIC_KEYS:
            vals = [t[k] for t in trial_list]
            s[f"{k}_mean"] = round(float(np.mean(vals)), 6)
            s[f"{k}_std"]  = round(float(np.std(vals, ddof=1)
                                         if len(vals) > 1 else 0.0), 6)
        s["trials"] = trial_list
        summary[alpha] = s

    return summary


# ─────────────────────────── results saving ───────────────────────────────────
def save_results(dataset: str, method: str,
                 summary: dict[float, dict]) -> None:
    RESULTS.mkdir(exist_ok=True)

    # JSON
    json_path = RESULTS / f"{dataset}_{method}_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        # convert float keys to strings for JSON compliance
        json.dump({str(k): v for k, v in summary.items()}, f,
                  indent=2, default=str)

    # LaTeX per alpha
    tex_path = RESULTS / f"{dataset}_{method}_results.tex"
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{Results: {dataset.replace('_',' ')} / {method.upper()}: "
        r"coverage, avg.\ set size, convexity, connectivity, G-AISL}}",
        f"\\label{{tab:{dataset}_{method}}}",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"$\alpha$ & Coverage & Avg.\ Size & Convexity & Connectivity & G-AISL \\",
        r"\midrule",
    ]
    for alpha in sorted(summary.keys()):
        s = summary[alpha]
        def f(k):
            return f"{s[k+'_mean']:.4f}$\\pm${s[k+'_std']:.4f}"
        lines.append(
            f"{alpha} & {f('coverage')} & {f('avg_size')} & "
            f"{f('convexity')} & {f('connectivity')} & {f('g_aisl_mean')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ─────────────────────────── summary table ────────────────────────────────────
def write_summary(all_results: dict, primary_alpha: float = 0.05) -> None:
    """Write RESULTS/summary_all.json and summary_all.tex."""
    RESULTS.mkdir(exist_ok=True)

    # flat list of rows
    rows = []
    for (ds, meth), summary in all_results.items():
        if primary_alpha not in summary:
            continue
        s = summary[primary_alpha]
        rows.append({
            "dataset": ds, "method": meth, "alpha": primary_alpha,
            **{k: s[k] for k in s if k not in ("trials", "n_trials", "alpha")},
        })

    # JSON
    with open(RESULTS / "summary_all.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"\n[SAVED] {RESULTS}/summary_all.json")

    # LaTeX
    datasets = sorted({r["dataset"] for r in rows})
    methods  = sorted({r["method"]  for r in rows})
    meth_ord = {m: i for i, m in enumerate(METHODS)}
    methods  = sorted(methods, key=lambda m: meth_ord.get(m, 99))

    DS_LABEL = {
        "2d_bimodal": "2D Grid",
        "gaze": "Gaze", "wine": "Wine", "runway": "Runway",
    }
    M_LABEL = {
        "lac":       "LAC",
        "aps":       "APS",
        "lac_hull":  r"LAC$_{\mathsf{hull}}$",
        "aps_hull":  r"APS$_{\mathsf{hull}}$",
        "fuzzy":     "Fuzzy",
        "oaps":      "O-APS",
        "oaps_hull": r"O-APS$_{\mathsf{hull}}$",
    }

    row_dict = {(r["dataset"], r["method"]): r for r in rows}

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{Summary at $\\alpha={primary_alpha}$: "
        r"Coverage / Avg.\ Size / Convexity (mean$\pm$std, 10 trials)}}",
        r"\label{tab:summary_all}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{ll" + "c" * len(datasets) + "}",
        r"\toprule",
        r"Method & Metric & " + " & ".join(DS_LABEL.get(d, d) for d in datasets) + r" \\",
        r"\midrule",
    ]

    for meth in methods:
        mlab = M_LABEL.get(meth, meth)
        for metric, mk, fmt in [
            ("Cov.", "coverage",    "{:.3f}"),
            ("Size", "avg_size",    "{:.2f}"),
            ("Conv.", "convexity",  "{:.3f}"),
        ]:
            cells = []
            for ds in datasets:
                r = row_dict.get((ds, meth))
                if r is None:
                    cells.append("--")
                else:
                    mu  = r.get(f"{mk}_mean", float("nan"))
                    std = r.get(f"{mk}_std",  0.0)
                    cells.append(fmt.format(mu) + r"$\pm$" + fmt.format(std))
            if metric == "Cov.":
                lines.append(
                    f"\\multirow{{3}}{{*}}{{{mlab}}} & {metric} & "
                    + " & ".join(cells) + r" \\"
                )
            else:
                lines.append(
                    f" & {metric} & " + " & ".join(cells) + r" \\"
                )
        lines.append(r"\midrule")

    lines += [
        r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}",
    ]
    tex_path = RESULTS / "summary_all.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {tex_path}")

    # console summary
    print(f"\n-- CP Summary (alpha={primary_alpha}) -----------------------------------")
    METRIC_KEYS = [
        ("coverage",    "Cov"),
        ("avg_size",    "Size"),
        ("convexity",   "Conv"),
        ("connectivity","Conn"),
        ("g_aisl_mean", "GAISL"),
    ]
    header = f"{'Dataset':<14} {'Method':<14} " + " ".join(f"{k[1]:>8}" for k in METRIC_KEYS)
    print(header)
    print("-" * 70)
    for ds in datasets:
        for meth in methods:
            r = row_dict.get((ds, meth))
            if r is None:
                continue
            vals = " ".join(
                f"{r.get(f'{k[0]}_mean', float('nan')):>8.4f}"
                for k in METRIC_KEYS
            )
            print(f"{ds:<14} {meth:<14} {vals}")
        print()


# ─────────────────────────── wine n_classes guard ─────────────────────────────
def _check_wine_nclasses(dataset: str) -> int:
    """Infer actual n_classes for wine from saved predictions."""
    if dataset != "wine":
        return _n_classes(dataset)
    for seed in SEEDS:
        p = NN_OUTPUT / "wine" / f"seed_{seed}" / "predictions.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            nc   = int(data["probs_test"].shape[1])
            return nc
    return 7   # default


# ─────────────────────────── entry point ──────────────────────────────────────
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run CP experiments for all SCCP datasets/methods")
    parser.add_argument("--datasets", nargs="+",
                        default=list({"2d_bimodal","gaze",
                                       "wine","runway"}),
                        help="Datasets to evaluate")
    parser.add_argument("--methods", nargs="+",
                        default=METHODS,
                        choices=METHODS,
                        help="Methods to evaluate (default: all)")
    parser.add_argument("--alphas", nargs="+", type=float,
                        default=ALPHAS,
                        help="Significance levels (default: 0.05 0.10 0.20)")
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=SEEDS,
                        help="Seeds (default: 42-51)")
    args = parser.parse_args(argv)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "SCORES").mkdir(exist_ok=True)

    all_results: dict = {}

    for ds in args.datasets:
        for meth in args.methods:
            print(f"\n-- {ds.upper()} / {meth.upper()} ---------------------------------")
            summary = run_method(ds, meth, args.seeds, args.alphas)
            all_results[(ds, meth)] = summary
            save_results(ds, meth, summary)
            if summary:
                alpha0 = min(summary.keys())
                s0     = summary[alpha0]
                print(f"   alpha={alpha0}: "
                      f"cov={s0['coverage_mean']:.3f}  "
                      f"size={s0['avg_size_mean']:.2f}  "
                      f"conv={s0['convexity_mean']:.3f}")

    primary_alpha = min(args.alphas)
    write_summary(all_results, primary_alpha)


if __name__ == "__main__":
    main()
