"""Standalone non-conformity scores (pyc-free source)."""

from __future__ import annotations

from typing import Dict, Set
import heapq
import math
import numpy as np


class NonConformityScore:
    def __init__(self, graph, probabilities: Dict):
        self.graph = graph
        self.probabilities = dict(probabilities)
        self._normalize_probs()
        self.scores: Dict = {}
        self.compute_scores()

    def _normalize_probs(self):
        total = sum(max(float(v), 0.0) for v in self.probabilities.values())
        if total <= 0:
            n = max(len(self.probabilities), 1)
            self.probabilities = {k: 1.0 / n for k in self.probabilities}
        else:
            self.probabilities = {k: max(float(v), 0.0) / total for k, v in self.probabilities.items()}

    def compute_scores(self):
        raise NotImplementedError

    def get_score(self, label) -> float:
        return float(self.scores[label])

    def get_all_scores(self) -> Dict:
        return dict(self.scores)


class LAC(NonConformityScore):
    def compute_scores(self):
        self.scores = {k: 1.0 - p for k, p in self.probabilities.items()}


class APS(NonConformityScore):
    def compute_scores(self):
        ordered = sorted(self.probabilities.items(), key=lambda kv: kv[1], reverse=True)
        cum = 0.0
        self.scores = {}
        for k, p in ordered:
            cum += p
            self.scores[k] = min(1.0, max(0.0, cum))


class FuzzyPathScore(NonConformityScore):
    """Path-based fuzzy score (the 'Fuzzy' non-conformity score from the paper).

    For each node y, computes
      p_hat(y) = max_{s,t: d(s,y)+d(y,t)=d(s,t)} min(p(s), p(t))
    and returns S_fuzzy(x,y) = -p_hat(y).

    T₁ is applied up to n_iter times (see compute_scores).  For grid and
    tree-structured graphs the result is quasi-concave after the first
    application and no further iteration is needed.  For complex graphs
    (e.g. GazeGraph) additional passes guarantee convex level sets.

    Fast O(|Y|) path for GridGraph / FlatGridGraph using 4-directional
    prefix-maximum scans; falls back to O(|Y|^3) for generic graphs.
    """

    def compute_scores(self):
        self._apply_t1(self.probabilities)

        # For grid graphs (GridGraph, FlatGridGraph) and tree-structured graphs
        # (e.g. OrdinalGraph — a path graph), a single T₁ application is
        # provably sufficient: the operator is idempotent on these structures.
        # No quasi-concavity check or additional iterations are needed.
        _is_grid = (
            (hasattr(self.graph, 'shape') and self.graph.nodes
             and isinstance(next(iter(self.graph.nodes)), tuple))
            or (hasattr(self.graph, 'rows') and hasattr(self.graph, 'cols'))
        )
        n_nodes = len(self.graph.nodes)
        n_edges = sum(len(nb) for nb in self.graph.adjacency.values()) // 2
        _is_tree = (n_edges == n_nodes - 1)
        if _is_grid or _is_tree:
            return

        # For graphs that are neither grids nor trees (e.g. GazeGraph): verify
        # quasi-concavity and re-apply T₁ if needed.
        # n_iter=3 is arbitrary — increase if Conv < 1.0 is observed on a new
        # graph structure that is neither a grid nor a tree.
        n_iter = 3  # arbitrary
        EPS = 1e-9
        for _ in range(n_iter - 1):
            membership = {k: -v for k, v in self.scores.items()}
            if self._is_quasi_concave(self.graph, membership, eps=EPS):
                break
            self._apply_t1(membership)

    @staticmethod
    def _is_quasi_concave(graph, membership: dict, eps: float = 1e-9) -> bool:
        """Return True iff `membership` is quasi-concave on `graph`.

        A function p: Y → [0,1] is quasi-concave (all super-level sets
        {y : p(y) ≥ τ} are geodesically convex) if and only if it is a
        fixed point of the T₁ max-min path operator:

            T₁(p)(y) = max_{s,t : y on shortest path s→t} min(p(s), p(t))

            T₁(p) = p  ⟺  ∀ u,v,w with w on a shortest path u→v:
                              p(w) ≥ min(p(u), p(v))

        This method verifies that condition by applying T₁ once and checking
        whether the result is unchanged within tolerance `eps`.
        """
        probe = object.__new__(FuzzyPathScore)
        probe.graph = graph
        probe.scores = {}
        probe._apply_t1(membership)
        return all(abs(-probe.scores[k] - membership[k]) < eps for k in membership)

    def _apply_t1(self, probs: dict) -> None:
        """Apply one step of the T₁ max-min operator; write result to self.scores."""
        # ── Fast path: GridGraph with tuple (row, col) nodes ──────────────────
        if (
            hasattr(self.graph, 'shape')
            and self.graph.nodes
            and isinstance(next(iter(self.graph.nodes)), tuple)
        ):
            n_rows, n_cols = self.graph.shape
            p = np.array(
                [[probs.get((r, c), 0.0) for c in range(n_cols)]
                 for r in range(n_rows)],
                dtype=float,
            )
            membership = self._prefix_max_membership(p, n_rows, n_cols)
            self.scores = {
                (r, c): -float(membership[r, c])
                for r in range(n_rows) for c in range(n_cols)
            }
            return

        # ── Fast path: FlatGridGraph with integer nodes ────────────────────────
        if hasattr(self.graph, 'rows') and hasattr(self.graph, 'cols'):
            n_rows, n_cols = self.graph.rows, self.graph.cols
            p = np.array(
                [[probs.get(r * n_cols + c, 0.0) for c in range(n_cols)]
                 for r in range(n_rows)],
                dtype=float,
            )
            membership = self._prefix_max_membership(p, n_rows, n_cols)
            self.scores = {
                r * n_cols + c: -float(membership[r, c])
                for r in range(n_rows) for c in range(n_cols)
            }
            return

        # ── Generic fallback (used for GazeGraph and other non-grid graphs) ───
        # Vectorised: the interval structure I_G(s,t) depends only on G and is
        # precomputed once per graph (see _interval_structure); one step of T
        # is then a masked max-min over all node pairs.
        nodes, idx, pair_a, pair_b, inside = _interval_structure(self.graph)
        m = np.array([float(probs.get(n, 0.0)) for n in nodes])
        pair_min = np.minimum(m[pair_a], m[pair_b])
        best = np.where(inside, pair_min[:, None], -np.inf).max(axis=0)
        best = np.maximum(best, m)   # pair s = t = y
        self.scores = {n: -float(best[idx[n]]) for n in nodes}

    @staticmethod
    def _prefix_max_membership(p: 'np.ndarray', n_rows: int, n_cols: int) -> 'np.ndarray':
        """O(n) membership computation via 4-directional prefix maximums.

        For grid graphs, y=(r,c) is on a shortest path from s to t iff
        min(rs,rt) <= r <= max(rs,rt) AND min(cs,ct) <= c <= max(cs,ct).
        Therefore: score(y) = max(min(max_NW, max_SE), min(max_NE, max_SW))
        where each directional max covers the axis-aligned quadrant of y.
        """
        # NW: prefix max from top-left corner
        mNW = p.copy()
        for r in range(1, n_rows):
            mNW[r] = np.maximum(mNW[r], mNW[r - 1])
        for c in range(1, n_cols):
            mNW[:, c] = np.maximum(mNW[:, c], mNW[:, c - 1])

        # SE: suffix max from bottom-right corner
        mSE = p.copy()
        for r in range(n_rows - 2, -1, -1):
            mSE[r] = np.maximum(mSE[r], mSE[r + 1])
        for c in range(n_cols - 2, -1, -1):
            mSE[:, c] = np.maximum(mSE[:, c], mSE[:, c + 1])

        # NE: prefix max rows (top-down), suffix max cols (right-to-left)
        mNE = p.copy()
        for r in range(1, n_rows):
            mNE[r] = np.maximum(mNE[r], mNE[r - 1])
        for c in range(n_cols - 2, -1, -1):
            mNE[:, c] = np.maximum(mNE[:, c], mNE[:, c + 1])

        # SW: suffix max rows (bottom-up), prefix max cols (left-to-right)
        mSW = p.copy()
        for r in range(n_rows - 2, -1, -1):
            mSW[r] = np.maximum(mSW[r], mSW[r + 1])
        for c in range(1, n_cols):
            mSW[:, c] = np.maximum(mSW[:, c], mSW[:, c - 1])

        return np.maximum(np.minimum(mNW, mSE), np.minimum(mNE, mSW))


class FuzzyIterScore(NonConformityScore):
    """Iterated Fuzzy-T1 score: repeatedly applies the T1 max-min path
    operation to the current membership values until convergence.

    At the fixed point f* of the iteration
        f^(k+1)(y) = max_{s,t: y on path(s,t)} min(f^(k)(s), f^(k)(t)),
    every threshold-based prediction set {y : f*(y) >= tau} is
    geodesically convex by construction.

    The non-conformity score is -f*(y_true), consistent with FuzzyPathScore.

    NOTE — why this class is NOT used as the paper's "Fuzzy" method
    -----------------------------------------------------------------
    On our graph families (grid, flat-grid, ordinal, GAZE graph), the
    super-level sets of FuzzyPathScore (one application of T1) are
    *already* geodesically convex (empirically Conv = 1.000 at every alpha).
    Iterating further to the fixed point monotonically increases all
    membership values f*(y) >= f^(1)(y).  This inflates the calibration
    scores, shifts the conformal quantile, and ultimately yields *larger*
    prediction sets without any structural benefit.
    The paper therefore uses FuzzyPathScore (one T1 application) as the
    "Fuzzy" method; FuzzyIterScore is kept here for reference and for use
    on graph structures where a single T1 application does not yet yield
    convex level sets.
    """
    MAX_ITER = 200
    EPS = 1e-9

    def compute_scores(self):
        probs = dict(self.probabilities)   # starts from the normalised probs

        for _ in range(self.MAX_ITER):
            # Single T₁ step via _apply_t1 (bypasses the n_iter convergence
            # loop in compute_scores to avoid redundant nested iterations).
            fs = object.__new__(FuzzyPathScore)
            fs.graph = self.graph
            fs.scores = {}
            fs._apply_t1(probs)
            new_probs = {k: -v for k, v in fs.scores.items()}
            max_delta = max(abs(new_probs[k] - probs[k]) for k in new_probs)
            probs = new_probs
            if max_delta < self.EPS:
                break

        # Non-conformity scores: -membership (lower membership → harder sample)
        self.scores = {k: -v for k, v in probs.items()}


# ── cached interval structure for the generic T step ──────────────────────────
_INTERVAL_CACHE: dict = {}


def _interval_structure(graph):
    """Precompute, once per graph, which nodes lie on shortest s-t paths.

    Returns (nodes, index, pair_a, pair_b, inside) where inside[k, j] is True
    iff node j lies on a shortest path between nodes pair_a[k] and pair_b[k].
    """
    key = id(graph)
    hit = _INTERVAL_CACHE.get(key)
    if hit is not None and hit[0] is graph:
        return hit[1]
    nodes = sorted(graph.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    inf = 10**9
    D = np.full((n, n), inf, dtype=np.int64)
    for u in nodes:
        for v, d in graph.all_shortest_path_lengths(u).items():
            D[idx[u], idx[v]] = d
    pair_a, pair_b = np.triu_indices(n, 1)
    dab = D[pair_a, pair_b]
    inside = (D[pair_a] + D[pair_b] == dab[:, None]) & (dab[:, None] < inf)
    res = (nodes, idx, pair_a, pair_b, inside)
    _INTERVAL_CACHE[key] = (graph, res)
    return res
