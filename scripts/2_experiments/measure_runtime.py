#!/usr/bin/env python3
"""Clean runtime measurement for the appendix: one dataset at a time, no
parallel jobs, hull cache cleared before each method. alpha = 0.1, 10 seeds;
runtime = calibration + test per seed (run_cp_all.run_seed).
Usage: python measure_runtime.py --datasets gaze wine
Output: results/camera_ready/runtime_clean.json (merged across calls)"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root
import argparse, json
from pathlib import Path
import numpy as np
import run_cp_all as R

R.RESULTS = Path("results/runtime")
OUT = Path("results/camera_ready") / "runtime_clean.json"
METHODS = ["lac", "aps", "oaps", "lac_hull", "aps_hull", "oaps_hull",
           "fuzzy_lac", "fuzzy_aps", "fuzzy_oaps"]
ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+"); a = ap.parse_args()
res = json.loads(OUT.read_text()) if OUT.exists() else {}
for ds in a.datasets:
    res.setdefault(ds, {})
    for m in METHODS:
        R._HULL_CACHE.clear()
        s = R.run_method(ds, m, R.SEEDS, [0.1])[0.1]
        rts = [t["runtime_s"] for t in s["trials"]]
        res[ds][m] = {"mean": float(np.mean(rts)), "std": float(np.std(rts))}
        print(ds, m, round(np.mean(rts), 3), round(np.std(rts), 3), flush=True)
OUT.write_text(json.dumps(res, indent=1))
