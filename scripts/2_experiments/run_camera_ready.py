#!/usr/bin/env python3
"""Camera-ready runs: all methods x datasets x alphas into results/camera_ready/.

Resumable: each (dataset, method, alpha) job is stored in results/camera_ready/_partial/;
once all alphas of a (dataset, method) exist, they are merged and written with
run_cp_all.save_results. Uses the corrected G-AISL (empty set = miss at
diam(G)) and the closure variants. RESULTS/ (submission) is left untouched.

Usage: python run_camera_ready.py [--worker k --workers K --budget SECONDS]
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import argparse
import json
import time
from pathlib import Path

import run_cp_all as R

R.RESULTS = Path("results/camera_ready")
PART = R.RESULTS / "_partial"
DATASETS = ["2d_bimodal", "gaze", "wine", "runway"]
METHODS = ["lac", "aps", "oaps", "lac_hull", "aps_hull", "oaps_hull",
           "fuzzy_lac", "fuzzy_aps", "fuzzy_oaps"]


def done(ds, m):
    return (R.RESULTS / f"{ds}_{m}_results.json").exists()


def merge(ds, m):
    parts = [PART / f"{ds}_{m}_{a}.json" for a in R.ALPHAS]
    if done(ds, m) or not all(p.exists() for p in parts):
        return
    summary = {a: json.loads(p.read_text()) for a, p in zip(R.ALPHAS, parts)}
    R.save_results(ds, m, summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget", type=float, default=1e9)
    args = ap.parse_args()
    PART.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    jobs = [(ds, m, a) for ds in DATASETS for m in METHODS for a in R.ALPHAS
            if not done(ds, m) and not (PART / f"{ds}_{m}_{a}.json").exists()]
    for ds, m, a in jobs[args.worker::args.workers]:
        if time.time() - t_start > args.budget:
            break
        t0 = time.time()
        s = R.run_method(ds, m, R.SEEDS, [a])[a]
        (PART / f"{ds}_{m}_{a}.json").write_text(json.dumps(s, default=float))
        print(f"{ds} {m} alpha={a} {time.time()-t0:.0f}s", flush=True)
    for ds in DATASETS:
        for m in METHODS:
            merge(ds, m)
    left = sum(1 for ds in DATASETS for m in METHODS if not done(ds, m))
    print(f"worker {args.worker}: methods still incomplete: {left}", flush=True)


if __name__ == "__main__":
    main()
