#!/usr/bin/env python3
"""
Phase 1: Train 3-layer MLP models for all 4 datasets.

Architecture : 3 hidden layers (256, 128, 64), ReLU, Softmax output
Optimizer    : Adam, lr=1e-3, weight_decay=1e-5
Training     : 100 epochs, batch_size=64, early stopping (patience=15)
Split        : 50 % train / 25 % calib / 25 % test
Calibration  : temperature scaling on calib set (minimise cross-entropy)

Output
------
NN_OUTPUT/{dataset}/seed_{k}/predictions.npz
    Keys: X_train, y_train, probs_train,
          X_calib, y_calib, probs_calib,
          X_test,  y_test,  probs_test,
          temperature, test_accuracy
NN_OUTPUT/Results.csv   – accuracy ± std per dataset
NN_OUTPUT/Results.tex   – LaTeX table

Usage
-----
    python train_mlp_all.py [--datasets 2d_bimodal gaze wine runway]
                            [--seeds 42 43 ... 51]
                            [--epochs 100]
"""

from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT / "sccp"))
_os.chdir(_ROOT)  # all paths are relative to the repository root

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ─────────────────────────── constants ────────────────────────────────────────
SEEDS        = list(range(42, 52))          # 10 trials
HIDDEN_SIZES = (256, 128, 64)
LR           = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS       = 100
BATCH_SIZE   = 64
PATIENCE     = 15                           # early-stopping patience

NN_OUTPUT = Path("nn_output")
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────── MLP ──────────────────────────────────────────────
class MLP3Layer(nn.Module):
    """3-hidden-layer MLP with ReLU activations."""

    def __init__(self, input_dim: int, n_classes: int,
                 hidden: tuple = HIDDEN_SIZES):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def logits(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        return self.net(t).cpu().numpy()

    def predict_proba(self, X: np.ndarray,
                      temperature: float = 1.0) -> np.ndarray:
        logits = self.logits(X) / max(temperature, 1e-4)
        logits -= logits.max(axis=1, keepdims=True)          # numerical stability
        exp    = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)


# ─────────────────────────── temperature scaling ──────────────────────────────
def find_temperature(logits_calib: np.ndarray,
                     y_calib: np.ndarray) -> float:
    """Minimise NLL on calibration logits – returns optimal temperature T."""
    def neg_nll(T: float) -> float:
        T = max(T, 1e-4)
        scaled = logits_calib / T
        scaled -= scaled.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        lsm = scaled - log_sum
        return float(-lsm[np.arange(len(y_calib)), y_calib].mean())

    res = minimize_scalar(neg_nll, bounds=(0.01, 20.0), method="bounded")
    return float(res.x)


# ─────────────────────────── training ─────────────────────────────────────────
def _balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse-frequency class weights, normalised so their mean = 1."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts = np.where(counts == 0, 1.0, counts)   # avoid div-by-zero
    w = 1.0 / counts
    return (w / w.mean()).astype(np.float32)


def train_model(X_train: np.ndarray, y_train: np.ndarray,
                n_classes: int, seed: int,
                epochs: int = EPOCHS,
                class_weights: np.ndarray | None = None) -> MLP3Layer:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MLP3Layer(X_train.shape[1], n_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=LR, weight_decay=WEIGHT_DECAY)

    if class_weights is not None:
        w = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
        criterion = nn.CrossEntropyLoss(weight=w)
    else:
        criterion = nn.CrossEntropyLoss()

    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long)
    loader = DataLoader(TensorDataset(Xt, yt),
                        batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    best_loss = float("inf")
    patience  = 0

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(loader)
        if epoch_loss < best_loss - 1e-5:
            best_loss, patience = epoch_loss, 0
        else:
            patience += 1
        if patience >= PATIENCE:
            break

    return model


# ─────────────────────────── data loaders ─────────────────────────────────────
def _split_random(X: np.ndarray, y: np.ndarray, seed: int,
                  train_frac: float = 0.50, calib_frac: float = 0.25):
    """Simple random 50/25/25 split."""
    rng   = np.random.RandomState(seed)
    idx   = rng.permutation(len(X))
    n_tr  = int(train_frac * len(X))
    n_cal = int(calib_frac * len(X))
    return (idx[:n_tr],
            idx[n_tr : n_tr + n_cal],
            idx[n_tr + n_cal :])


def load_2d_bimodal(seed: int):
    from datasets_source import DataGenerator
    # Paper spec: N=3000, modes at (3,3)/(6,7), graph-distance label sampling
    X, y, _ = DataGenerator.generate_2d_bimodal_grid(
        n_samples=3000, grid_shape=(10, 10), seed=seed)
    tr, ca, te = _split_random(X, y, seed)
    sc = StandardScaler().fit(X[tr])
    X  = sc.transform(X)
    return X[tr], y[tr], X[ca], y[ca], X[te], y[te], 100, sc


def load_wine(seed: int):
    p  = Path("data/WINE/winequality-red.csv")
    df = pd.read_csv(p, sep=";")
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    y_raw = df["quality"].to_numpy().astype(int)
    le    = LabelEncoder()
    y     = le.fit_transform(y_raw)
    n_cls = len(le.classes_)

    X  = df.drop(columns=["quality"]).to_numpy(dtype=float)
    tr, ca, te = _split_random(X, y, seed)
    sc = StandardScaler().fit(X[tr])
    X  = sc.transform(X)
    return X[tr], y[tr], X[ca], y[ca], X[te], y[te], n_cls, sc


def load_gaze(seed: int):
    """Load GAZE with proper driver-group splits (no driver leakage)."""
    df = pd.read_csv("data/GAZE/gazedataset.csv", index_col=0)

    # ── filter invalid rows ──────────────────────────────────────────────────
    df = df.loc[~((df["5"] == -1) & (df["6"] == -1) & (df["7"] == -1))]
    df = df.loc[df["72"].isin(range(8))]

    # ── driver-ID mapping (from paper notebook) ──────────────────────────────
    driver_id_map = {
        403:1, 1:2, 60:2, 129:2,
        7:3, 24:3, 78:3, 93:3, 147:3, 95:3, 98:3, 153:3,
        168:3, 190:3, 212:3, 186:3, 235:3, 247:3, 256:3,
        11:4, 17:4, 29:4, 70:4, 86:4, 173:4, 404:4, 405:4,
        406:4, 412:4, 413:4,
        12:5, 15:5, 16:5, 83:5, 22:5, 25:5, 68:5, 198:5,
        199:5, 209:5, 216:5, 230:5,
        112:6, 3:6, 143:6, 192:6,
        2:7, 5:8, 14:8, 272:8,
        8:9, 138:9, 9:10, 18:11, 42:11, 400:11,
        226:12, 19:12, 20:13, 43:13, 80:13, 211:13, 224:13,
        21:14, 58:14, 67:14, 402:15, 23:15, 49:15, 401:15,
        26:16, 185:16, 27:17, 244:17, 37:18, 45:18,
        38:19, 89:19, 180:19, 88:20, 203:20, 44:20, 66:20,
        121:20, 246:20, 46:21, 214:22, 254:22, 56:23,
        74:24, 119:24, 410:24, 200:25, 189:26, 157:27,
        417:28, 84:29, 92:29, 85:30, 91:30, 104:30, 116:30,
        77:31, 81:31, 118:31, 241:31, 250:31,
        416:32, 418:32, 94:32, 99:32, 111:32, 191:32,
        407:32, 408:32, 411:32, 414:32, 415:32, 409:32,
    }
    driver_glasses = {2, 3, 8, 10, 14, 30, 31, 17, 19}

    df["_driver_id"] = df["73"].map(driver_id_map)
    df = df.dropna(subset=["_driver_id"])
    df["_driver_id"] = df["_driver_id"].astype(int)

    # exclude glasses drivers
    df = df.loc[~df["_driver_id"].isin(driver_glasses)]

    FEAT_COLS = [str(i) for i in range(2, 72)]   # '2' … '71'  (col 72 = label)
    X      = df[FEAT_COLS].to_numpy(dtype=float)
    y      = df["72"].to_numpy(dtype=int)
    groups = df["_driver_id"].to_numpy(dtype=int)

    # ── GroupShuffleSplit: train 50 %, rest 50 % ─────────────────────────────
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    tr, rest = next(gss1.split(X, y, groups=groups))

    sc = StandardScaler().fit(X[tr])
    X  = sc.transform(X)

    # split rest into calib 50 % / test 50 % (= 25 % / 25 % of total)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    ca_loc, te_loc = next(gss2.split(X[rest], y[rest], groups=groups[rest]))
    ca, te = rest[ca_loc], rest[te_loc]

    return X[tr], y[tr], X[ca], y[ca], X[te], y[te], 8, sc


def load_runway(seed: int):
    """Load RentTheRunway with GroupShuffleSplit by user_id."""
    DATA = Path("data/RUNWAY/renttherunway_final_data.json")
    records = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    df = pd.DataFrame(records)

    # ── target: fit (3) × rating (5) = 15 classes ────────────────────────────
    FIT   = {"small": 0, "fit": 1, "large": 2}
    RATE  = {2: 0, 4: 1, 6: 2, 8: 3, 10: 4}

    def parse_rating(r):
        try:
            return RATE.get(int(r), -1)
        except (TypeError, ValueError):
            return -1

    def create_target(fit, rating):
        fi = FIT.get(fit, -1)
        ri = parse_rating(rating)
        return fi * 5 + ri if fi >= 0 and ri >= 0 else -1

    df["target"] = df.apply(
        lambda r: create_target(r["fit"], r["rating"]), axis=1)
    df = df[df["target"] >= 0]

    # ── numeric features ──────────────────────────────────────────────────────
    def parse_height(s):
        if pd.isna(s):
            return np.nan
        m = re.match(r"(\d+)'?\s*(\d*)", str(s))
        if m:
            return int(m.group(1)) * 12 + (int(m.group(2)) if m.group(2) else 0)
        return np.nan

    def parse_weight(s):
        if pd.isna(s):
            return np.nan
        m = re.search(r"(\d+)", str(s))
        return float(m.group(1)) if m else np.nan

    X_df = pd.DataFrame()
    X_df["height"]     = df["height"].apply(parse_height)
    X_df["weight"]     = df["weight"].apply(parse_weight)
    X_df["age"]        = pd.to_numeric(df["age"],  errors="coerce")
    X_df["size"]       = pd.to_numeric(df["size"], errors="coerce")
    X_df["bust_num"]   = df["bust size"].str.extract(r"(\d+)", expand=False).astype(float)

    valid = X_df.dropna().index
    df    = df.loc[valid]
    X_df  = X_df.loc[valid].reset_index(drop=True)

    # ── categorical OHE ───────────────────────────────────────────────────────
    cats = pd.get_dummies(
        df[["body type", "category", "rented for"]].reset_index(drop=True),
        columns=["body type", "category", "rented for"],
        drop_first=False,
    )
    X = np.hstack([X_df.values, cats.values]).astype(float)
    y = df["target"].values.astype(int)

    user_ids = df["user_id"].values

    # ── subsample to at most 40k rows (keep group structure intact) ───────────
    MAX_SAMPLES = 40_000
    if len(y) > MAX_SAMPLES:
        rng_sub = np.random.RandomState(seed)
        sub_idx = rng_sub.choice(len(y), size=MAX_SAMPLES, replace=False)
        sub_idx.sort()
        X, y, user_ids = X[sub_idx], y[sub_idx], user_ids[sub_idx]

    # ── GroupShuffleSplit by user_id ──────────────────────────────────────────
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    tr, rest = next(gss1.split(X, y, groups=user_ids))

    sc = StandardScaler().fit(X[tr])
    X  = sc.transform(X)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    ca_loc, te_loc = next(gss2.split(X[rest], y[rest], groups=user_ids[rest]))
    ca, te = rest[ca_loc], rest[te_loc]

    return X[tr], y[tr], X[ca], y[ca], X[te], y[te], 15, sc


# ─────────────────────────── dataset registry ─────────────────────────────────
DATASETS = {
    "2d_bimodal": load_2d_bimodal,
    "gaze":       load_gaze,
    "wine":       load_wine,
    "runway":     load_runway,
}


# ─────────────────────────── main runner ──────────────────────────────────────
def run_dataset(name: str, load_fn, seeds: list[int],
                epochs: int = EPOCHS) -> list[float]:
    """Train 10 seeds for one dataset, save predictions.npz, return accuracies."""
    print(f"\n{'='*72}")
    print(f"  Dataset: {name.upper()}")
    print(f"{'='*72}")

    accs: list[float] = []

    for seed in seeds:
        t0  = time.time()
        out = NN_OUTPUT / name / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        npz = out / "predictions.npz"

        if npz.exists():
            data = np.load(npz, allow_pickle=True)
            acc  = float(data["test_accuracy"].flat[0])
            print(f"  seed={seed}  [cached] test_acc={acc:.4f}")
            accs.append(acc)
            continue

        try:
            (X_tr, y_tr,
             X_ca, y_ca,
             X_te, y_te, n_cls, sc) = load_fn(seed)
        except Exception as e:
            print(f"  seed={seed}  [ERROR loading] {e}")
            continue

        model = train_model(X_tr, y_tr, n_cls, seed, epochs=epochs,
                             class_weights=_balanced_weights(y_tr, n_cls))

        # Temperature scaling
        lg_ca   = model.logits(X_ca)
        T       = find_temperature(lg_ca, y_ca)
        lg_tr   = model.logits(X_tr)
        lg_te   = model.logits(X_te)

        probs_tr = model.predict_proba(X_tr, T)
        probs_ca = model.predict_proba(X_ca, T)
        probs_te = model.predict_proba(X_te, T)

        preds_te = probs_te.argmax(axis=1)
        acc      = float((preds_te == y_te).mean())
        elapsed  = time.time() - t0

        # ── save predictions (all splits) ────────────────────────────────
        np.savez_compressed(
            npz,
            X_train=X_tr, y_train=y_tr, probs_train=probs_tr,
            X_calib=X_ca, y_calib=y_ca, probs_calib=probs_ca,
            X_test=X_te,  y_test=y_te,  probs_test=probs_te,
            temperature=np.array([T]),
            test_accuracy=np.array([acc]),
            train_time_s=np.array([elapsed]),
            # scaler parameters – needed to score arbitrary new x values
            scaler_mean=sc.mean_,
            scaler_scale=sc.scale_,
        )

        # ── save model weights ────────────────────────────────────────────
        torch.save(model.state_dict(), out / "model.pt")
        json.dump(
            {"input_dim": int(X_tr.shape[1]),
             "n_classes": int(n_cls),
             "hidden_sizes": list(HIDDEN_SIZES),
             "temperature": float(T)},
            open(out / "model_config.json", "w"),
        )

        print(f"  seed={seed}  T={T:.3f}  test_acc={acc:.4f}  ({elapsed:.1f}s)")
        accs.append(acc)

    return accs


def write_results_table(results: dict[str, list[float]]) -> None:
    """Write Results.csv and Results.tex."""
    rows = []
    for ds, accs in results.items():
        accs_arr = np.array(accs)
        rows.append({
            "dataset": ds,
            "n_trials": len(accs_arr),
            "mean_acc": float(accs_arr.mean()),
            "std_acc":  float(accs_arr.std(ddof=1) if len(accs_arr) > 1 else 0.0),
        })

    df = pd.DataFrame(rows)
    csv_path = NN_OUTPUT / "Results.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"\n[SAVED] {csv_path}")

    # LaTeX
    tex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{MLP Test Accuracy (mean $\pm$ std over 10 trials)}",
        r"\label{tab:mlp_accuracy}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Dataset & Accuracy & $\pm$ Std \\",
        r"\midrule",
    ]
    ds_labels = {
        "2d_bimodal": "2D Bimodal Grid",
        "gaze":       "Driver Gaze",
        "wine":       "Wine Quality",
        "runway":     "RentTheRunway",
    }
    for row in rows:
        label = ds_labels.get(row["dataset"], row["dataset"])
        tex_lines.append(
            f"{label} & {row['mean_acc']:.4f} & {row['std_acc']:.4f} \\\\"
        )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    tex_path = NN_OUTPUT / "Results.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {tex_path}")

    # Print summary
    print("\n-- Accuracy Summary ------------------------------------------")
    for row in rows:
        print(f"  {row['dataset']:<16}  "
              f"{row['mean_acc']:.4f} +/- {row['std_acc']:.4f}")


# ─────────────────────────── entry point ──────────────────────────────────────
def main(argv=None):
    parser = argparse.ArgumentParser(description="Train MLP for all SCCP datasets")
    parser.add_argument("--datasets", nargs="+",
                        default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()),
                        help="Which datasets to train (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=SEEDS,
                        help="Seeds to use (default: 42-51)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Max training epochs (default: 100)")
    args = parser.parse_args(argv)

    NN_OUTPUT.mkdir(exist_ok=True)
    print(f"Device : {DEVICE}")
    print(f"Seeds  : {args.seeds}")
    print(f"Epochs : {args.epochs}")

    results: dict[str, list[float]] = {}
    for ds_name in args.datasets:
        accs = run_dataset(ds_name, DATASETS[ds_name],
                           args.seeds, args.epochs)
        results[ds_name] = accs

    write_results_table(results)


if __name__ == "__main__":
    main()
