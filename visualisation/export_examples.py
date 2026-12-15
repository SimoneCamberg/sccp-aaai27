#!/usr/bin/env python3
"""Export a few real test examples per dataset for visualisation/index.html.

Uses the camera-ready (post-rebuttal) setup: NN_OUTPUT seed 42, calibration
scores from results/camera_ready/SCORES, 9 methods (base / base+hull / fuzzy-hull for
LAC, APS, OAPS). Run from the repository root:

    python visualisation/export_examples.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sccp"))
import run_cp_all as R  # noqa: E402

R.NN_OUTPUT = ROOT / "nn_output"
CR = ROOT / "results" / "camera_ready"
SEED = 42
ALPHAS = [0.2, 0.1, 0.05]
BASES = ["lac", "aps", "oaps"]
METHODS = [m for b in BASES for m in (b, f"{b}_hull", f"fuzzy_{b}")]
N_EXAMPLES = 6
POOL = 400  # candidate test points scanned for interesting examples

META = {
    "2d_bimodal": dict(
        title="2D bimodal (synthetic)", kind="grid", rows=10, cols=10,
        labels=[f"({r},{c})" for r in range(10) for c in range(10)],
        note="10×10 grid label graph; features are 2D points, true label is a grid cell."),
    "gaze": dict(
        title="GAZE (driver gaze zones)", kind="custom",
        labels=["right shoulder", "right mirror", "inner mirror", "left mirror",
                "left shoulder", "windshield", "center console", "speedometer"],
        # positions of v1..v8 in Figure 1 of the paper (paper/fig1_graph_on_cabin.svg), as
        # fractions of the cabin image; class index <- figure node: 0<-v6, 1<-v5, 2<-v4,
        # 3<-v1, 4<-v2, 5<-v3, 6<-v7, 7<-v8 (identical graph topology)
        pos=[[0.961, 0.324], [0.910, 0.553], [0.586, 0.167], [0.050, 0.376],
             [0.072, 0.622], [0.362, 0.324], [0.586, 0.800], [0.375, 0.706]],
        bg="assets/gaze_cabin.jpg",
        note="8 gaze zones on the vehicle cabin (Figure 1 of the paper); edges = adjacent zones."),
    "wine": dict(
        title="Wine Quality", kind="chain",
        labels=[f"quality {q}" for q in range(3, 9)],
        note="Ordinal chain of quality scores 3–8."),
    "runway": dict(
        title="Rent the Runway", kind="grid", rows=3, cols=5,
        labels=[f"{f} · rating {r}" for f in ("small", "fit", "large") for r in (2, 4, 6, 8, 10)],
        rowLabels=["small", "fit", "large"], colLabels=["2", "4", "6", "8", "10"],
        note="3×5 grid: fit (rows) × rating (columns)."),
}


def node_index(graph, node):
    nodes = sorted(graph.nodes)
    return nodes.index(node)


def set_to_idx(graph, s):
    order = {n: i for i, n in enumerate(sorted(graph.nodes))}
    return sorted(order[n] for n in s)


def q_hats(ds, method):
    out = {}
    cal = np.load(CR / "SCORES" / ds / method / f"seed_{SEED}.npz")["cal_scores"]
    for a in ALPHAS:
        out[a] = R._calibration_quantile(cal, a)
    return out


def sets_for(ds, graph, method, probs_rows, q):
    return R._predict_sets_test(method, graph, probs_rows, q)


def pick_examples(ds, graph, probs, y):
    pool = np.arange(min(POOL, len(y)))
    qa = q_hats(ds, "aps")[0.1]
    qf = q_hats(ds, "fuzzy_aps")[0.1]
    base = sets_for(ds, graph, "aps", probs[pool], qa)
    fuzz = sets_for(ds, graph, "fuzzy_aps", probs[pool], qf)
    ent = -(probs[pool] * np.log(probs[pool] + 1e-12)).sum(1)
    yn = [R._int_to_node(v, graph) for v in y[pool]]
    chosen = []

    def add(cands, k):
        for i in cands:
            if len([c for c in chosen if c[1] == k]) >= 1 and k != "uncertain":
                break
            if int(pool[i]) not in [c[0] for c in chosen]:
                chosen.append((int(pool[i]), k))
                if k != "uncertain" or len([c for c in chosen if c[1] == k]) >= 2:
                    break

    nonconvex = [i for i in range(len(pool)) if base[i] and not R._is_convex(base[i], graph)]
    add(sorted(nonconvex, key=lambda i: -len(base[i])), "base set not convex")
    rescued = [i for i in range(len(pool)) if yn[i] not in base[i] and yn[i] in fuzz[i]]
    add(rescued, "fuzzy-hull covers, base misses")
    add(list(np.argsort(-ent)), "uncertain")
    conf = [i for i in np.argsort(ent) if yn[i] in base[i]]
    add(conf, "confident")
    missed = [i for i in range(len(pool)) if yn[i] not in fuzz[i]]
    add(missed, "missed by all")
    for i in np.argsort(-ent):  # fill up
        if len(chosen) >= N_EXAMPLES:
            break
        if int(pool[i]) not in [c[0] for c in chosen]:
            chosen.append((int(pool[i]), "uncertain"))
    return chosen[:N_EXAMPLES]


def results_table(ds):
    tab = {}
    for m in METHODS:
        f = CR / f"{ds}_{m}_results.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        tab[m] = {str(a): {k: d[str(a)][k] for k in
                           ("coverage_mean", "avg_size_mean", "convexity_mean",
                            "connectivity_mean", "g_aisl_mean_mean")}
                  for a in ALPHAS if str(a) in d}
    return tab


def main():
    out = {"seed": SEED, "alphas": ALPHAS, "methods": METHODS, "datasets": {}}
    for ds, meta in META.items():
        graph = R._make_graph(ds)
        z = np.load(R.NN_OUTPUT / ds / f"seed_{SEED}" / "predictions.npz", allow_pickle=True)
        probs, y = z["probs_test"], z["y_test"].astype(int)
        nodes = sorted(graph.nodes)
        edges = sorted({tuple(sorted((node_index(graph, a), node_index(graph, b))))
                        for a in nodes for b in graph.adjacency[a]})
        qs = {m: q_hats(ds, m) for m in METHODS}
        examples = []
        for idx, why in pick_examples(ds, graph, probs, y):
            row = probs[idx:idx + 1]
            ex = {"test_index": idx, "why": why, "y": int(y[idx]),
                  "probs": [round(float(p), 4) for p in probs[idx]], "sets": {}}
            if ds == "2d_bimodal":
                ex["x"] = [round(float(v), 3) for v in z["X_test"][idx]]
            for m in METHODS:
                ex["sets"][m] = {}
                for a in ALPHAS:
                    s = sets_for(ds, graph, m, row, qs[m][a])[0]
                    ex["sets"][m][str(a)] = {
                        "nodes": set_to_idx(graph, s),
                        "connected": bool(R._is_connected(s, graph)),
                        "convex": bool(R._is_convex(s, graph)),
                    }
            examples.append(ex)
        if "bg" in meta:  # embed background image so index.html stays self-contained
            import base64
            from PIL import Image
            bgp = Path(__file__).parent / meta["bg"]
            w, h = Image.open(bgp).size
            meta = dict(meta, bg="data:image/jpeg;base64," + base64.b64encode(bgp.read_bytes()).decode(),
                        bgW=w, bgH=h)
        entry = dict(meta, n_nodes=len(nodes), edges=edges, examples=examples,
                     test_accuracy=round(float(z["test_accuracy"][0]), 4),
                     results=results_table(ds))
        if ds == "2d_bimodal":
            sub = np.random.default_rng(0).choice(len(y), 400, replace=False)
            entry["scatter"] = [[round(float(z["X_test"][i][0]), 3),
                                 round(float(z["X_test"][i][1]), 3), int(y[i])] for i in sub]
        out["datasets"][ds] = entry
        print(ds, [(e["test_index"], e["why"]) for e in examples], flush=True)
    (Path(__file__).parent / "examples.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()


def build_html():
    here = Path(__file__).parent
    data = (here / "examples.json").read_text()
    tpl = (here / "template.html").read_text()
    (here / "index.html").write_text(tpl.replace("/*__DATA__*/null", data))


if __name__ == "__main__":
    build_html()
