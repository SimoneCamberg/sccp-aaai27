"""Closure of an arbitrary base non-conformity score (SCCP with a base score).

For a base score s(x, y) in [0, 1] (lower = more conforming), define the
membership m(y) = 1 - s(x, y) and compute its geodesic quasi-concave closure
m* = T^k m by iterating the max-min operator T until the fixed point
(Lemma 8 / Prop. 9 of the paper). The non-conformity score is -m*(y).

Because the superlevel sets of m* are exactly the geodesic hulls of the
superlevel sets of m, calibrating -m* is identical to "hull, then
(re)calibrate" for that base score.  With LAC as base score, m = p and
m* = p*, i.e. the paper's Fuzzy score.

The membership is NOT renormalised: m is used exactly as derived from the
base score, so scores stay comparable across inputs x.
"""

from __future__ import annotations

from typing import Dict

from non_conformity_scores_source import LAC, APS, FuzzyPathScore
from oaps_score import OAPSScore


def _t_step(graph, membership: Dict) -> Dict:
    """One application of T to a membership function (no normalisation)."""
    probe = object.__new__(FuzzyPathScore)
    probe.graph = graph
    probe.scores = {}
    probe._apply_t1(membership)
    return {k: -v for k, v in probe.scores.items()}


def closure(graph, membership: Dict, max_iter: int = 200, eps: float = 1e-12):
    """Iterate T to the fixed point. Returns (closure, number of changing steps)."""
    m = dict(membership)
    for k in range(max_iter):
        m_new = _t_step(graph, m)
        if max(abs(m_new[n] - m[n]) for n in m) < eps:
            return m_new, k
        m = m_new
    return m, max_iter


class ClosureScore:
    """Non-conformity score -T*(1 - s_base) for a given base score class."""

    BASE = None  # set in subclasses

    def __init__(self, graph, probabilities: Dict):
        self.graph = graph
        base_scores = self.BASE(graph, probabilities).get_all_scores()
        membership = {n: 1.0 - float(base_scores.get(n, 1.0)) for n in graph.nodes}
        m_star, self.n_iter = closure(graph, membership)
        self.scores = {n: -float(v) for n, v in m_star.items()}

    def get_score(self, label) -> float:
        return float(self.scores[label])

    def get_all_scores(self) -> Dict:
        return dict(self.scores)


class ClosureLAC(ClosureScore):
    BASE = LAC


class ClosureAPS(ClosureScore):
    BASE = APS


class ClosureOAPS(ClosureScore):
    BASE = OAPSScore
