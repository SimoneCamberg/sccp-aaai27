"""O-APS (Ordered APS / Greedy Expansion Score)
=================================================
Non-conformity score for graph-structured label spaces.

Idea
----
Standard APS sorts *all* labels globally by descending probability and takes
the cumulative sum up to the true label.  The resulting prediction sets can be
*disconnected*: a label with slightly lower probability that is far from the
mode may be included before a high-probability neighbour is reached.

O-APS fixes this by expanding *locally*: starting from the label with the
highest probability (the "seed"), it repeatedly adds the highest-probability
neighbour on the boundary of the already-selected set.  The non-conformity
score for a label `y` is the cumulative probability mass at the moment `y`
is added to the growing region.

Properties
----------
* Prediction sets are **connected** by construction (greedy expansion never
  skips across the graph).
* Unlike the post-hoc hull approach (APS+Hull), connectivity is intrinsic to
  the scoring, not applied as a repair step.
* Unlike Fuzzy, O-APS does *not* guarantee geodesic convexity—only
  connectivity.
* Runtime: O(|Y|² ) naïve, but typically much faster in practice because the
  prediction set is small and BFS boundary updates are incremental.

API
---
Identical to LAC / APS / FuzzyPathScore in non_conformity_scores_source.py:

    scorer = OAPSScore(graph, probs_dict)
    s      = scorer.get_score(y_true_node)    # calibration: one float
    all_s  = scorer.get_all_scores()          # prediction:  {node -> score}

Parameters
----------
graph       : any Graph subclass from graph_utils_source
              (GridGraph, GazeGraph, OrdinalGraph, FlatGridGraph, …)
probs_dict  : dict  node -> probability  (must sum to ~1)

References
----------
* Angelopoulos et al. (2021). "Adaptive Prediction Sets." ICLR 2021.
  (O-APS is the graph-connectivity–preserving analogue.)
"""

from __future__ import annotations

from typing import Dict


class OAPSScore:
    """Ordered / Greedy APS non-conformity score.

    Produces connected prediction sets by greedily expanding from the
    highest-probability label along graph edges.
    """

    def __init__(self, graph, probabilities: Dict):
        self.graph = graph
        self.probabilities = {n: float(probabilities.get(n, 0.0))
                              for n in graph.nodes}
        self._scores: Dict | None = None

    # ------------------------------------------------------------------
    def _compute(self) -> Dict:
        """Core algorithm: greedy boundary expansion."""
        probs = self.probabilities

        # Seed = label with highest probability
        seed = max(probs, key=probs.__getitem__)
        selected = {seed}
        cumulative = probs[seed]
        scores = {seed: cumulative}

        while len(selected) < len(self.graph.nodes):
            # Collect unselected neighbours of the current region
            boundary = set()
            for u in selected:
                for v in self.graph.get_neighbors(u):
                    if v not in selected:
                        boundary.add(v)

            if not boundary:
                break  # graph is disconnected or all nodes visited

            # Pick highest-probability boundary node
            nxt = max(boundary, key=lambda n: probs[n])
            selected.add(nxt)
            cumulative += probs[nxt]
            scores[nxt] = min(1.0, max(0.0, cumulative))

        # Assign score 1.0 to any unreachable nodes
        for n in self.graph.nodes:
            if n not in scores:
                scores[n] = 1.0

        return scores

    # ------------------------------------------------------------------
    def get_score(self, node) -> float:
        """Non-conformity score for a single node (calibration)."""
        if self._scores is None:
            self._scores = self._compute()
        return float(self._scores.get(node, 1.0))

    def get_all_scores(self) -> Dict:
        """Non-conformity scores for all nodes (prediction)."""
        if self._scores is None:
            self._scores = self._compute()
        return dict(self._scores)
