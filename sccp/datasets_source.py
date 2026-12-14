"""Standalone dataset utilities (pyc-free source)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from graph_utils_source import create_ordinal_graph, create_cabin_graph


class DataGenerator:
	"""Synthetic and real dataset loaders used by SCCP experiments."""

	@staticmethod
	def _make_probs_from_label(y: np.ndarray, n_classes: int, sigma: float = 1.25) -> np.ndarray:
		idx = np.arange(n_classes)[None, :]
		yy = y[:, None]
		scores = np.exp(-((idx - yy) ** 2) / (2.0 * sigma * sigma))
		scores /= scores.sum(axis=1, keepdims=True)
		return scores

	@staticmethod
	def generate_1d_bimodal(n_samples: int = 3000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""Bimodal Age dataset (App. A in paper).

		Latent age ~ 0.5*N(22,4^2) + 0.5*N(55,5^2), discretised to 10 classes.
		Features: Income = 20000 + N(0,5000^2), Tech = 60 + N(0,10^2).
		Both features are independent of the label (intentionally weak predictors)
		so the MLP must rely on the population prior, producing bimodal posteriors.

		Discretisation: y = clip( int((age - 5) / 7), 0, 9 )
		  => mode-1 centre at y=2  (age~22), mode-2 centre at y=7  (age~55)
		"""
		rng = np.random.default_rng(seed)

		# --- latent age from GMM -------------------------------------------
		mode = rng.integers(0, 2, size=n_samples)   # 0 or 1 with equal prob
		age  = np.where(
			mode == 0,
			rng.normal(22.0, 4.0, size=n_samples),
			rng.normal(55.0, 5.0, size=n_samples),
		)

		# --- discretise: y in {0,...,9} ------------------------------------
		y = np.clip(((age - 5.0) / 7.0).astype(int), 0, 9)

		# --- features: purely independent of the label --------------------
		income = 20_000.0 + rng.normal(0.0, 5_000.0, size=n_samples)
		tech   = 60.0    + rng.normal(0.0,    10.0,  size=n_samples)
		X = np.column_stack([income, tech])

		# --- oracle probs: marginal p(y) estimated from large ref sample --
		ref_age = np.concatenate([
			np.random.default_rng(0).normal(22.0, 4.0, 500_000),
			np.random.default_rng(0).normal(55.0, 5.0, 500_000),
		])
		ref_y   = np.clip(((ref_age - 5.0) / 7.0).astype(int), 0, 9)
		marginal = np.bincount(ref_y, minlength=10).astype(float)
		marginal /= marginal.sum()
		probs = np.tile(marginal, (n_samples, 1))

		return X, y.astype(int), probs

	@staticmethod
	def generate_2d_bimodal_grid(
		n_samples: int = 3000,
		grid_shape: Tuple[int, int] = (10, 10),
		seed: int = 42,
	) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""Bimodal 2D Grid Manifold (App. B in paper).

		Modes at mA=(3,3) and mB=(6,7) with equal probability.
		P(y=n | m*) proportional to exp(-tau * d_G(m*, n)), tau=0.8,
		where d_G is the Manhattan distance on the grid.
		Features: x_i = (r_i, c_i) + N(0, 1.2^2 * I).
		"""
		rng  = np.random.default_rng(seed)
		rows, cols = grid_shape
		tau  = 0.8
		mA   = np.array([3, 3])
		mB   = np.array([6, 7])

		# all node coordinates as (rows*cols, 2) array
		nodes = np.array([(r, c) for r in range(rows) for c in range(cols)],
						 dtype=int)

		# graph-distance-based label distributions (Manhattan = exact grid BFS)
		dist_A = np.abs(nodes[:, 0] - mA[0]) + np.abs(nodes[:, 1] - mA[1])
		dist_B = np.abs(nodes[:, 0] - mB[0]) + np.abs(nodes[:, 1] - mB[1])
		pA = np.exp(-tau * dist_A); pA /= pA.sum()
		pB = np.exp(-tau * dist_B); pB /= pB.sum()

		# sample mode and then label node
		mode = rng.integers(0, 2, size=n_samples)
		node_idx = np.empty(n_samples, dtype=int)
		maskA, maskB = mode == 0, mode == 1
		nA, nB = int(maskA.sum()), int(maskB.sum())
		if nA:
			node_idx[maskA] = rng.choice(rows * cols, size=nA, p=pA)
		if nB:
			node_idx[maskB] = rng.choice(rows * cols, size=nB, p=pB)

		y            = node_idx.astype(int)
		label_coords = nodes[y].astype(float)  # (n_samples, 2)

		# features: noisy coordinates (sigma=1.2)
		X = label_coords + rng.normal(0.0, 1.2, size=label_coords.shape)

		# oracle probs: mode-specific distributions
		probs = np.where(mode[:, None] == 0, pA[None, :], pB[None, :])

		return X, y, probs.astype(float)

	@staticmethod
	def generate_wine_quality_structured(n_samples: int = 300, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		rng = np.random.default_rng(seed)
		p = Path(__file__).resolve().parent.parent / "data" / "WINE" / "winequality-red.csv"
		df = pd.read_csv(p, sep=';')
		df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
		df = df.iloc[: min(n_samples, len(df))]

		y_raw = df['quality'].to_numpy().astype(int)
		uq = sorted(np.unique(y_raw))
		mapper = {q: i for i, q in enumerate(uq)}
		y = np.array([mapper[v] for v in y_raw], dtype=int)

		x = df.drop(columns=['quality']).to_numpy(dtype=float)
		x_mean = x.mean(axis=0, keepdims=True)
		x_std = x.std(axis=0, keepdims=True) + 1e-8
		x = (x - x_mean) / x_std

		probs = DataGenerator._make_probs_from_label(y, n_classes=len(uq), sigma=0.9)
		# add a tiny jitter and renormalize for less deterministic ties
		probs += rng.uniform(0.0, 1e-4, size=probs.shape)
		probs /= probs.sum(axis=1, keepdims=True)

		return x, y, probs

	@staticmethod
	def generate_gaze_zone_data(n_samples: int = 300, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		p = Path(__file__).resolve().parent.parent / "data" / "GAZE" / "gazedataset.csv"
		df = pd.read_csv(p)
		if df.columns[0].startswith('Unnamed') or df.columns[0] == '':
			df = df.drop(columns=[df.columns[0]])

		df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
		df = df.iloc[: min(n_samples, len(df))]

		x = df.to_numpy(dtype=float)
		x_mean = x.mean(axis=0, keepdims=True)
		x_std = x.std(axis=0, keepdims=True) + 1e-8
		x = (x - x_mean) / x_std

		# Deterministic pseudo-labeling into 8 zones from first two principal-like axes.
		a = x[:, 0]
		b = x[:, 1] if x.shape[1] > 1 else x[:, 0]
		a_bin = np.digitize(a, np.quantile(a, [0.33, 0.66]))
		b_bin = np.digitize(b, np.quantile(b, [0.33, 0.66]))
		y = np.clip(a_bin * 3 + b_bin, 0, 7).astype(int)

		# Four deterministic group IDs for GroupShuffleSplit.
		gsrc = x[:, 2] if x.shape[1] > 2 else a
		groups = np.digitize(gsrc, np.quantile(gsrc, [0.25, 0.5, 0.75])).astype(int)

		probs = DataGenerator._make_probs_from_label(y, n_classes=8, sigma=1.1)
		return x, y, probs, groups

	@staticmethod
	def load_renttherunway_cp_data(
		npz_path: str = "calibrated_predictions_seed_42.npz",
		split: str = "test"
	) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""
		Loads the pre-calculated, temperature-scaled probabilities for the RentTheRunway dataset.
		Uses the output from the neural network training script.
		"""
		p = Path(npz_path)
		if not p.exists():
			raise FileNotFoundError(
				f"Missing {npz_path}! Please run the PyTorch MLP script first."
			)

		data = np.load(p, allow_pickle=True)

		if split == "test":
			probs = data['test_probs']
			y = data['test_y']
		elif split == "calib":
			probs = data['calib_probs']
			y = data['calib_y']
		else:
			raise ValueError("Split must be 'test' or 'calib'.")

		# Für Graph-CP im Y-Raum wird X in der Thresholding-Phase oft nicht mehr benötigt.
		# Wir geben ein Dummy-X zurück, um deine bestehende Signatur (X, y, probs) strikt einzuhalten.
		x_dummy = np.zeros((len(y), 1))

		return x_dummy, y, probs


__all__ = [
    'DataGenerator',
    'create_ordinal_graph',
    'create_cabin_graph',
    'create_grid_graph',
    'create_renttherunway_graph', # Neu hinzugefügt
]
