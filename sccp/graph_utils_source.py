"""Standalone graph utilities (pyc-free source)."""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Set, Tuple


class Graph:
    """Base undirected graph with helper algorithms."""

    def __init__(self):
        self.nodes: Set = set()
        self.adjacency: Dict = {}

    def get_neighbors(self, node):
        return self.adjacency.get(node, set())

    def all_shortest_path_lengths(self, src) -> Dict:
        """Return {node: distance} from src via a single BFS. 100x faster than
        calling shortest_path_length() for every node individually."""
        dist = {src: 0}
        q = deque([src])
        while q:
            cur = q.popleft()
            d = dist[cur] + 1
            for nb in self.get_neighbors(cur):
                if nb not in dist:
                    dist[nb] = d
                    q.append(nb)
        return dist

    def shortest_path_length(self, src, dst) -> int:
        if src == dst:
            return 0
        q = deque([(src, 0)])
        seen = {src}
        while q:
            cur, d = q.popleft()
            for nb in self.get_neighbors(cur):
                if nb == dst:
                    return d + 1
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, d + 1))
        return 10**9

    def is_connected(self, node_set: Iterable) -> bool:
        s = set(node_set)
        if len(s) <= 1:
            return True
        start = next(iter(s))
        q = deque([start])
        seen = {start}
        while q:
            cur = q.popleft()
            for nb in self.get_neighbors(cur):
                if nb in s and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return len(seen) == len(s)

    def geodesic_convex_hull(self, node_set: Iterable) -> Set:
        closed = set(node_set)
        if len(closed) <= 1:
            return closed

        changed = True
        while changed:
            changed = False
            nodes = list(closed)
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    a, b = nodes[i], nodes[j]
                    dab = self.shortest_path_length(a, b)
                    for v in self.nodes:
                        if v in closed:
                            continue
                        if self.shortest_path_length(a, v) + self.shortest_path_length(v, b) == dab:
                            closed.add(v)
                            changed = True
        return closed

    def is_geodesically_convex(self, node_set: Iterable) -> bool:
        s = set(node_set)
        if len(s) <= 1:
            return True
        return self.geodesic_convex_hull(s) == s


class OrdinalGraph(Graph):
    """1D chain graph over labels [0, n_labels-1]."""

    def __init__(self, n_labels: int):
        super().__init__()
        self.n_labels = int(n_labels)
        self.nodes = set(range(self.n_labels))
        self.adjacency = {i: set() for i in range(self.n_labels)}
        for i in range(self.n_labels):
            if i > 0:
                self.adjacency[i].add(i - 1)
            if i < self.n_labels - 1:
                self.adjacency[i].add(i + 1)

    def is_geodesically_convex(self, node_set: Iterable) -> bool:
        s = set(node_set)
        if len(s) <= 1:
            return True
        lo, hi = min(s), max(s)
        return s == set(range(lo, hi + 1))


class GridGraph(Graph):
    """2D 4-neighbor grid graph with tuple nodes (row, col)."""

    def __init__(self, shape: Tuple[int, int]):
        super().__init__()
        self.shape = tuple(shape)
        rows, cols = self.shape
        self.nodes = {(r, c) for r in range(rows) for c in range(cols)}
        self.adjacency = {n: set() for n in self.nodes}
        for r in range(rows):
            for c in range(cols):
                n = (r, c)
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols:
                        self.adjacency[n].add((rr, cc))

    def geodesic_convex_hull_grid(self, node_set: Iterable) -> Set:
        """O(k) hull: on a 4-connected grid the geodesic convex hull equals
        the bounding-box fill (every shortest path stays inside the box)."""
        s = set(node_set)
        if len(s) <= 1:
            return s
        rmin = min(n[0] for n in s)
        rmax = max(n[0] for n in s)
        cmin = min(n[1] for n in s)
        cmax = max(n[1] for n in s)
        return {(r, c) for r in range(rmin, rmax + 1)
                       for c in range(cmin, cmax + 1)}

    def is_geodesically_convex(self, node_set: Iterable) -> bool:
        """O(k) check: a set is convex iff it fills its own bounding box."""
        s = set(node_set)
        if len(s) <= 1:
            return True
        rmin = min(n[0] for n in s)
        rmax = max(n[0] for n in s)
        cmin = min(n[1] for n in s)
        cmax = max(n[1] for n in s)
        return len(s) == (rmax - rmin + 1) * (cmax - cmin + 1)

    def geodesic_convex_hull(self, node_set: Iterable) -> Set:
        """O(k²·box) hull via bounding-box fill – delegates to geodesic_convex_hull_grid."""
        return self.geodesic_convex_hull_grid(node_set)

class FlatGridGraph(Graph):
    """
    2D 4-neighbor grid graph using flat integer nodes [0, rows*cols - 1].
    Perfectly aligns with neural network outputs (like a PyTorch LabelEncoder).
    """

    def __init__(self, shape: Tuple[int, int]):
        super().__init__()
        self.shape = tuple(shape)
        self.rows, self.cols = self.shape
        self.nodes = set(range(self.rows * self.cols))
        self.adjacency = {n: set() for n in self.nodes}
        
        for r in range(self.rows):
            for c in range(self.cols):
                n = r * self.cols + c
                # Check all 4 directions
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.rows and 0 <= cc < self.cols:
                        nn = rr * self.cols + cc
                        self.adjacency[n].add(nn)

    def geodesic_convex_hull(self, node_set: Iterable) -> Set:
        """
        Extremely fast O(|S|) Geodesic Convex Hull computation.
        Instead of running expensive shortest-path checks, we just compute 
        the 2D bounding box and map it back to flat indices!
        """
        s = set(node_set)
        if len(s) <= 1:
            return s
        
        # 1. Finde die Bounding Box
        rmin, rmax = self.rows, -1
        cmin, cmax = self.cols, -1
        
        for n in s:
            r, c = divmod(n, self.cols) # divmod wandelt 1D flat_index in (r, c) um!
            if r < rmin: rmin = r
            if r > rmax: rmax = r
            if c < cmin: cmin = c
            if c > cmax: cmax = c
            
        # 2. Fülle die Box (Die "Hull")
        hull = set()
        for r in range(rmin, rmax + 1):
            for c in range(cmin, cmax + 1):
                hull.add(r * self.cols + c)
                
        return hull

    def is_geodesically_convex(self, node_set: Iterable) -> bool:
        """O(k) check: set is convex iff it fills its own bounding box."""
        s = set(node_set)
        if len(s) <= 1:
            return True
        rows_in = [n // self.cols for n in s]
        cols_in = [n % self.cols for n in s]
        return len(s) == (max(rows_in) - min(rows_in) + 1) * (max(cols_in) - min(cols_in) + 1)


def create_renttherunway_graph() -> FlatGridGraph:
    """Creates the 3x5 FlatGridGraph for the RentTheRunway task."""
    return FlatGridGraph((3, 5))


class CabinGraph(Graph):
    """Small 8-zone cabin topology used by gaze experiments."""

    def __init__(self):
        super().__init__()
        self.nodes = set(range(8))
        self.adjacency = {n: set() for n in self.nodes}
        edges = [
            (0, 1), (1, 2), (2, 3),
            (0, 4), (1, 5), (2, 6), (3, 7),
            (4, 5), (5, 6), (6, 7),
        ]
        for a, b in edges:
            self.adjacency[a].add(b)
            self.adjacency[b].add(a)


class GazeGraph(Graph):
    """8-zone driver-gaze graph used in the paper experiments.

    Zones (classes 0-7):
      0=right_shoulder, 1=right_mirror, 2=inner_mirror, 3=left_mirror,
      4=left_shoulder, 5=front, 6=center_console, 7=speedometer

    Edges from UAI_Paper_Results.ipynb (notebook topology).
    """

    EDGES = [
        (0, 1), (1, 2), (1, 6), (2, 6),
        (2, 5), (6, 5), (7, 6), (7, 5),
        (4, 5), (4, 7), (3, 4),
    ]
    CLASS_NAMES = [
        "r_shoulder", "r_mirror", "inner_mirror", "l_mirror",
        "l_shoulder", "front", "center_console", "speedometer",
    ]

    def __init__(self):
        super().__init__()
        self.nodes = set(range(8))
        self.adjacency = {n: set() for n in self.nodes}
        for a, b in self.EDGES:
            self.adjacency[a].add(b)
            self.adjacency[b].add(a)


def create_gaze_graph() -> GazeGraph:
    """Creates the 8-node GazeGraph with notebook topology."""
    return GazeGraph()


def create_ordinal_graph(n_labels: int) -> OrdinalGraph:
    return OrdinalGraph(n_labels)


def create_grid_graph(shape: Tuple[int, int]) -> GridGraph:
    return GridGraph(shape)


def create_cabin_graph() -> CabinGraph:
    return CabinGraph()
