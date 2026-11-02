"""Global ordering: turn a compatibility matrix into chains, separately from scoring.

Input is a matrix L of log-odds that node j directly follows node i. Without
flips the nodes are pieces. With flips they are views (as in features.py: view
k is piece k // 2, k % 2 = 1 means turned 180°), L is 2n x 2n, and every piece
must be used in exactly one of its views. Output is a contract.Solution.

Methods
  greedy     path cover, best join first (solver.assemble on dense input; an
             equivalent sparse version on top-k candidates for large inputs)
  tsp        asymmetric TSP over an open path (a dummy node closes the tour),
             solved with LKH-2 (pip package `elkai`) or OR-Tools routing with
             guided local search. Unknown orientation is a generalised TSP
             (one view per piece) via the Noon-Bean transformation for LKH,
             or disjunctions for OR-Tools.
  sinkhorn   relaxed permutation: (Gumbel-)Sinkhorn marginals with an
             end-of-chain slack, decoded by a sparse assignment (cycles broken
             at their weakest link) or, with flips, by the greedy cover.

Several pages at once (mixed=True). Arc costs are truncated at the break cost
of `break_logodds` (cost' = min(cost, break)), so one tour over all strips is
the optimal path cover with a fixed price per chain; the tour is then cut
wherever L < break_logodds. Two strategies:
  single     one solve over everything (dense up to DENSE_MAX nodes; above
             that, greedy fragments at high confidence are contracted and the
             fragments are ordered by one TSP)
  cluster    recursive spectral bisection of the symmetrised affinity into
             clusters of at most `max_cluster` pieces, a TSP per cluster, then
             chains are merged across clusters greedily (chain-level contraction)

Per-join confidence for review: Sinkhorn marginal of the join (tau = 1, with
the same end-of-chain slack), or a margin over the best alternative successor
of i / predecessor of j, squashed with a sigmoid.

Scale: everything above the dense limit works on top-k candidate lists
(`Compat.from_topk`), and every TSP solve has a time limit.

CLI:
  python -m strip.global_solve <dataset> <compat.npz> <out_solution.json>
         [--method tsp|greedy|sinkhorn] [--mixed | --single-page]
compat.npz holds `ids` (pieces) and `L` (n x n, or 2n x 2n over views).
Without either flag every ground-truth page is solved on its own (the papers'
single-page protocol; needs ground_truth.json). --mixed solves the whole pile at
once and cuts it into chains at --break. --single-page orders all strips as one
chain with no cuts and no ground truth: for real material known to be one page
(--mixed at the default break cuts a single page into several chains).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

from .contract import GroundTruth, PageTruth, PieceTruth, Solution, provenance

NEG = -1e30            # "join everything" threshold (finite, so -inf pairs stay excluded)
DENSE_MAX = 5000       # nodes above which nothing is solved densely
COST_RANGE = 50.0      # log-odds range kept when costs are made integer
COST_SCALE = 2000.0    # integer cost units per log-odds unit


# --------------------------------------------------------------------------- compat


class Compat:
    """Log-odds L[i, j] that node j directly follows node i, dense or top-k sparse.

    Sparse form: idx[i] are i's candidate successors (-1 = padding), val[i] their
    log-odds (descending), and `floor` stands in for every non-candidate pair.
    """

    def __init__(self, n: int, dense: np.ndarray | None = None, idx: np.ndarray | None = None,
                 val: np.ndarray | None = None, floor: float = -COST_RANGE, flips: bool = False):
        self.n, self.dense, self.idx, self.val, self.floor, self.flips = n, dense, idx, val, floor, flips
        self._cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def from_dense(cls, L: np.ndarray, flips: bool = False) -> "Compat":
        L = np.array(L, dtype=np.float32)
        L[~np.isfinite(L) & ~np.isneginf(L)] = -np.inf          # NaN -> forbidden
        n = len(L)
        np.fill_diagonal(L, -np.inf)
        if flips:
            k = np.arange(n)
            L[k, k ^ 1] = -np.inf
        fin = L[np.isfinite(L)]
        floor = float(fin.min()) if fin.size else -COST_RANGE
        return cls(n, dense=L, floor=floor, flips=flips)

    @classmethod
    def from_topk(cls, idx: np.ndarray, val: np.ndarray, floor: float | None = None,
                  flips: bool = False) -> "Compat":
        idx = np.asarray(idx, np.int64)
        val = np.asarray(val, np.float32).copy()
        n = len(idx)
        rows = np.arange(n)[:, None]
        bad = (idx < 0) | (idx == rows) | (flips & ((idx // 2) == (rows // 2)))
        val[bad] = -np.inf
        idx = np.where(bad, -1, idx)
        order = np.argsort(-val, axis=1, kind="stable")
        idx, val = np.take_along_axis(idx, order, 1), np.take_along_axis(val, order, 1)
        if floor is None:
            fin = val[np.isfinite(val)]
            floor = float(fin.min()) - 1.0 if fin.size else -COST_RANGE
        return cls(n, idx=idx, val=val, floor=floor, flips=flips)

    @property
    def is_dense(self) -> bool:
        return self.dense is not None

    def candidates(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k successors per node: idx [n, k] (-1 = none) and log-odds [n, k], descending."""
        if not self.is_dense:
            return self.idx[:, :k], self.val[:, :k]
        k = min(k, self.n - 1)
        if k not in self._cands:
            idx = np.empty((self.n, k), np.int64)
            val = np.empty((self.n, k), np.float32)
            for s in range(0, self.n, 2048):
                block = self.dense[s:s + 2048]
                part = np.argpartition(-block, k - 1, axis=1)[:, :k]
                pv = np.take_along_axis(block, part, 1)
                o = np.argsort(-pv, axis=1, kind="stable")
                idx[s:s + 2048] = np.take_along_axis(part, o, 1)
                val[s:s + 2048] = np.take_along_axis(pv, o, 1)
            idx[~np.isfinite(val)] = -1
            self._cands[k] = (idx, val)
        return self._cands[k]

    def sub(self, nodes: np.ndarray) -> np.ndarray:
        """Dense log-odds among `nodes` (non-candidates get the floor)."""
        nodes = np.asarray(nodes)
        if self.is_dense:
            return self.dense[np.ix_(nodes, nodes)].copy()
        m = len(nodes)
        out = np.full((m, m), self.floor, np.float32)
        pos = np.full(self.n, -1)
        pos[nodes] = np.arange(m)
        idx, val = self.idx[nodes], self.val[nodes]
        ok = (idx >= 0)
        cols = np.where(ok, pos[np.maximum(idx, 0)], -1)
        r, c = np.nonzero(cols >= 0)
        out[r, cols[r, c]] = val[r, c]
        np.fill_diagonal(out, -np.inf)
        if self.flips:
            same = (nodes[:, None] // 2) == (nodes[None, :] // 2)
            out[same] = -np.inf
        return out

    def value(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        i, j = np.asarray(i, np.int64), np.asarray(j, np.int64)
        if self.is_dense:
            return self.dense[i, j].astype(np.float64)
        hit = self.idx[i] == j[:, None]
        v = np.where(hit, self.val[i], -np.inf).max(axis=1) if len(i) else np.zeros(0)
        out = np.where(hit.any(axis=1), v, self.floor).astype(np.float64)
        out[i == j] = -np.inf
        if self.flips:
            out[(i // 2) == (j // 2)] = -np.inf
        return out


def _as_compat(L, flips: bool) -> Compat:
    return L if isinstance(L, Compat) else Compat.from_dense(L, flips)


# --------------------------------------------------------------------------- chains


def _orient_chain(chain: list[int], orient: np.ndarray | None) -> list[int]:
    """With flips: turn a chain of views the right way up by summed orientation evidence."""
    if orient is not None and sum(orient[c] for c in chain) < 0:
        return [c ^ 1 for c in reversed(chain)]
    return chain


def contract(compat: Compat, chains: list[list[int]], k: int = 20):
    """Chain-level compatibility: each chain becomes one node (two with flips: as is,
    and reversed + turned). Returns (compat over chain nodes, expand function)."""
    flips = compat.flips
    if flips:
        first = np.array([x for c in chains for x in (c[0], c[-1] ^ 1)])
        last = np.array([x for c in chains for x in (c[-1], c[0] ^ 1)])
    else:
        first = np.array([c[0] for c in chains])
        last = np.array([c[-1] for c in chains])
    m = len(first)
    group = np.arange(m) // 2 if flips else np.arange(m)

    def expand(paths: list[list[int]]) -> list[list[int]]:
        out = []
        for p in paths:
            nodes = []
            for cv in p:
                c = chains[cv // 2] if flips else chains[cv]
                if flips and cv % 2:
                    c = [x ^ 1 for x in reversed(c)]
                nodes += list(c)
            out.append(nodes)
        return out

    if compat.is_dense and m <= DENSE_MAX:
        Lc = compat.dense[np.ix_(last, first)].copy()
        Lc[group[:, None] == group[None, :]] = -np.inf
        return Compat(m, dense=Lc, floor=compat.floor, flips=flips), expand
    idx, val = compat.candidates(k)
    first_of = np.full(compat.n, -1)
    first_of[first] = np.arange(m)
    ci = idx[last]
    cidx = np.where(ci >= 0, first_of[np.maximum(ci, 0)], -1)
    cval = np.where(cidx >= 0, val[last], -np.inf)
    cidx[(cidx >= 0) & (group[np.maximum(cidx, 0)] == group[:, None])] = -1
    return Compat.from_topk(cidx, cval, compat.floor, flips), expand


# --------------------------------------------------------------------------- greedy


def greedy_dense(compat: Compat, threshold: float, orient: np.ndarray | None = None) -> list[list[int]]:
    """Greedy path cover through solver.assemble (the existing pipeline's assembler)."""
    from .solver import assemble

    n = compat.n
    if compat.flips:
        P = compat.dense.astype(np.float64)
        views = [SimpleNamespace(id=str(k // 2), flipped=bool(k % 2),
                                 orient_score=0.0 if orient is None else float(orient[k]))
                 for k in range(n)]
    else:
        P = np.full((2 * n, 2 * n), -np.inf)
        P[0::2, 0::2] = compat.dense
        views = [SimpleNamespace(id=str(k // 2), flipped=bool(k % 2), orient_score=0.0)
                 for k in range(2 * n)]
    sol = assemble(views, P, threshold=threshold, allow_flips=compat.flips, orient_gate=np.inf)
    flipped = set(sol.flipped)
    out = []
    for chain in sol.chains:
        if compat.flips:
            out.append([2 * int(p) + (p in flipped) for p in chain])
        else:
            out.append([int(p) for p in chain])
    return out


def greedy_sparse(compat: Compat, threshold: float, k: int = 20,
                  orient: np.ndarray | None = None) -> list[list[int]]:
    """The same path cover as solver.assemble on top-k candidate joins only."""
    n, flips = compat.n, compat.flips
    idx, val = compat.candidates(k)
    r, c = np.nonzero(idx >= 0)
    i, j, v = r, idx[r, c], val[r, c]
    keep = np.isfinite(v) & (v >= threshold)
    i, j, v = i[keep], j[keep], v[keep]
    order = np.lexsort((j, i, -v))
    n_pieces = n // 2 if flips else n
    parent = np.arange(n_pieces)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    below = np.full(n, -1)
    above = np.full(n, -1)
    chosen = np.full(n_pieces, -1)
    for e in order:
        a, b = int(i[e]), int(j[e])
        if below[a] >= 0 or above[b] >= 0:
            continue
        pa, pb = (a // 2, b // 2) if flips else (a, b)
        if flips:
            if chosen[pa] not in (-1, a) or chosen[pb] not in (-1, b):
                continue
        ra, rb = find(pa), find(pb)
        if ra == rb:
            continue
        parent[ra] = rb
        below[a], above[b] = b, a
        if flips:
            chosen[pa], chosen[pb] = a, b
    out = []
    for p in range(n_pieces):
        if flips:
            v = chosen[p] if chosen[p] >= 0 else (
                2 * p if orient is None or orient[2 * p] >= orient[2 * p + 1] else 2 * p + 1)
        else:
            v = p
        if above[v] >= 0:
            continue
        chain = [v]
        while below[chain[-1]] >= 0:
            chain.append(int(below[chain[-1]]))
        out.append(chain)
    return out


def greedy(compat: Compat, threshold: float, orient=None, k: int = 20) -> list[list[int]]:
    if compat.is_dense and compat.n <= DENSE_MAX:
        return greedy_dense(compat, threshold, orient)
    return greedy_sparse(compat, threshold, k, orient)


def join_all(compat: Compat, chains: list[list[int]], orient=None) -> list[int]:
    """Concatenate chains into one, best chain-level joins first."""
    while len(chains) > 1:
        cc, expand = contract(compat, chains)
        if cc.is_dense or cc.n <= DENSE_MAX:
            cc = Compat(cc.n, dense=cc.sub(np.arange(cc.n)), floor=cc.floor, flips=cc.flips) \
                if not cc.is_dense else cc
        merged = expand(greedy(cc, NEG, orient=None))
        if len(merged) == len(chains):           # nothing joinable: concatenate as is
            return [x for c in merged for x in c]
        chains = merged
    return chains[0]


# --------------------------------------------------------------------------- TSP


def _int_costs(L: np.ndarray, break_logodds: float | None) -> tuple[np.ndarray, int]:
    """Integer arc costs from log-odds (lower = better), truncated at the break cost.

    The kept range adapts to the matrix (max - 1st percentile, at least
    COST_RANGE, at most 400 log-odds), with the scale chosen so costs stay below
    COST_RANGE * COST_SCALE. A fixed 50 log-odds window clipped 99.97% of the
    Serbian learned matrix (median -42, max +51) to one flat value, and LKH then
    lost to greedy."""
    fin = np.isfinite(L)
    cap = float(L[fin].max()) if fin.any() else 0.0
    rng_ = COST_RANGE
    if fin.any():
        rng_ = float(np.clip(cap - np.percentile(L[fin], 1), COST_RANGE, 400.0))
    scale = COST_SCALE * COST_RANGE / rng_
    Lc = np.clip(np.where(fin, L, cap - rng_), cap - rng_, cap)
    C = np.rint((cap - Lc) * scale).astype(np.int64)
    forbid = int(rng_ * scale * 4)
    C[~fin] = forbid
    if break_logodds is not None:
        b = int(np.rint((cap - np.clip(break_logodds, cap - rng_, cap)) * scale))
        C = np.minimum(C, b)
    return C, forbid


def _lkh(A: np.ndarray, time_limit: float, seed: int, runs: int = 1,
         candidates: str = "nn") -> list[int]:
    from elkai import _elkai

    m = len(A)
    body = "\n".join(" ".join(map(str, row)) for row in A.tolist())
    problem = (f"TYPE : ATSP\nDIMENSION : {m}\nEDGE_WEIGHT_TYPE : EXPLICIT\n"
               f"EDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n{body}\nEOF\n")
    # Nearest-neighbour candidates: LKH's default alpha-nearness candidates (from
    # subgradient 1-trees) miss the good arcs on real compatibility matrices with
    # hub strips (D1: worse than greedy by 80%); 10 nearest neighbours do not.
    # (The flips/GTSP transformation is the exception: see tsp_paths.)
    params = (f"PROBLEM_FILE = :stdin:\nRUNS = {runs}\nMAX_TRIALS = {max(100, min(m, 2000))}\n"
              f"TIME_LIMIT = {time_limit}\nSEED = {seed + 1}\nTRACE_LEVEL = 0\n"
              + ("SUBGRADIENT = NO\nCANDIDATE_SET_TYPE = NEAREST-NEIGHBOR\nMAX_CANDIDATES = 10\n"
                 if candidates == "nn" else ""))
    return [x - 1 for x in _elkai.solve_problem(params, problem)]


def _ortools(C: np.ndarray, groups: list[list[int]] | None, time_limit: float) -> list[int]:
    """Open path from the depot (last node). `groups`: visit exactly one node of each."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    m = len(C)
    manager = pywrapcp.RoutingIndexManager(m, 1, m - 1)
    routing = pywrapcp.RoutingModel(manager)
    cb = routing.RegisterTransitMatrix(C.tolist())
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    if groups:
        for g in groups:
            routing.AddDisjunction([manager.NodeToIndex(x) for x in g])
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromMilliseconds(int(time_limit * 1000))
    sol = routing.SolveWithParameters(p)
    idx, out = routing.Start(0), []
    while not routing.IsEnd(idx):
        out.append(manager.IndexToNode(idx))
        idx = sol.Value(routing.NextVar(idx))
    return out


def _brute(L: np.ndarray, flips: bool, break_logodds: float | None) -> list[int]:
    """Exact open path for tiny instances (reference for tests)."""
    m = len(L)
    Lt = L if break_logodds is None else np.maximum(L, break_logodds)
    pieces = range(m // 2) if flips else range(m)
    best, best_path = -np.inf, None
    for perm in itertools.permutations(pieces):
        for views in (itertools.product((0, 1), repeat=len(perm)) if flips else [None]):
            path = [2 * p + o for p, o in zip(perm, views)] if flips else list(perm)
            s = sum(Lt[a, b] for a, b in zip(path, path[1:]))
            if s > best:
                best, best_path = s, path
    return best_path


def path_value_of(L: np.ndarray, path: list[int]) -> float:
    p = np.asarray(path)
    return float(L[p[:-1], p[1:]].sum()) if len(p) > 1 else 0.0


def tsp_paths(L: np.ndarray, flips: bool = False, break_logodds: float | None = None,
              backend: str = "lkh", time_limit: float = 10.0, seed: int = 0,
              orient: np.ndarray | None = None) -> list[list[int]]:
    """Open-path ATSP (GTSP with flips) over a dense log-odds matrix; returns local
    node paths, cut where L < break_logodds."""
    m = len(L)
    n_pieces = m // 2 if flips else m
    if n_pieces <= 3:
        path = _brute(L, flips, break_logodds)
    else:
        C, forbid = _int_costs(L, break_logodds)
        if backend == "ortools":
            groups = [[2 * p, 2 * p + 1] for p in range(n_pieces)] if flips else None
            A = np.zeros((m + 1, m + 1), np.int64)
            A[:m, :m] = C
            path = _ortools(A, groups, time_limit)[1:]
        elif flips:
            # Noon-Bean: enter piece p at view v, step to v^1 at 0, leave from v^1
            # with the cost of leaving v, plus M on every inter-piece arc.
            M = forbid * 2
            A = np.zeros((m + 1, m + 1), np.int64)
            other = np.arange(m) ^ 1
            A[:m, :m] = C[other] + M
            A[np.arange(m), other] = 0
            A[np.arange(m), np.arange(m)] = 0
            A[:m, m] = M
            A[m, :m] = M
            # Noon-Bean: every inter-piece arc carries +M, so nearest-neighbour candidates
            # are uninformative here; alpha-nearness works (D2-sized, flips: +28% log-odds)
            tour = _lkh(A, time_limit, seed, candidates="alpha")
            s = tour.index(m)
            seq = tour[s + 1:] + tour[:s]
            seen, path = set(), []
            for v in seq:                      # chosen view = where the piece is entered
                if v // 2 not in seen:
                    seen.add(v // 2)
                    path.append(v)
        else:
            A = np.zeros((m + 1, m + 1), np.int64)
            A[:m, :m] = C
            tour = _lkh(A, time_limit, seed)
            s = tour.index(m)
            path = tour[s + 1:] + tour[:s]
    if n_pieces > 3:   # safety net: a time-limited heuristic must not lose to greedy
        g = join_all(Compat.from_dense(L, flips), greedy_dense(Compat.from_dense(L, flips), NEG))
        Lt = L if break_logodds is None else np.maximum(L, break_logodds)
        if path_value_of(Lt, g) > path_value_of(Lt, path) + 1e-6:
            path = g
    paths, cur = [], [path[0]]
    for a, b in zip(path, path[1:]):
        if break_logodds is not None and not (L[a, b] >= break_logodds):
            paths.append(cur)
            cur = []
        cur.append(b)
    paths.append(cur)
    return [_orient_chain(p, orient) for p in paths] if flips else paths


# --------------------------------------------------------------------------- clustering


def affinity(compat: Compat, k: int = 10, tau: float = 0.5) -> sparse.csr_matrix:
    """Symmetric piece-level affinity: Sinkhorn join marginals on the top-k graph.

    Raw top-k scores make a poor graph (most of a strip's k candidates are
    near-ties from other pages); balancing rows against columns leaves weight
    mostly on mutually preferred pairs, so pages show up as dense paths."""
    end = float(np.median(compat.candidates(k)[1][:, 0]))
    idx, P, _, _ = sinkhorn_marginals(compat, end, tau, k)
    r, c = np.nonzero((idx >= 0) & (P > 1e-4))
    j = idx[r, c]
    pr, pc = (r // 2, j // 2) if compat.flips else (r, j)
    n = compat.n // 2 if compat.flips else compat.n
    W = sparse.coo_matrix((P[r, c], (pr, pc)), shape=(n, n)).tocsr()
    W = W + W.T
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def spectral_clusters(W: sparse.csr_matrix, max_size: int, min_frac: float = 0.2,
                      info: dict | None = None) -> list[np.ndarray]:
    """Recursive spectral bisection: split each connected part at the normalised-cut
    sweep of its Fiedler vector until every part has at most max_size nodes. If the
    eigensolver does not converge, that part is split at a random order instead and
    info["spectral_no_convergence"] counts it."""
    out, stack = [], [np.arange(W.shape[0])]
    while stack:
        nodes = stack.pop()
        if len(nodes) <= max_size:
            out.append(nodes)
            continue
        Ws = W[nodes][:, nodes]
        ncomp, lab = connected_components(Ws, directed=False)
        if ncomp > 1:
            # small components are kept together up to max_size, large ones split further
            comps = [nodes[lab == c] for c in range(ncomp)]
            comps.sort(key=len)
            buf = []
            for comp in comps:
                if len(comp) > max_size:
                    stack.append(comp)
                elif sum(map(len, buf)) + len(comp) > max_size:
                    out.append(np.concatenate(buf))
                    buf = [comp]
                else:
                    buf.append(comp)
            if buf:
                out.append(np.concatenate(buf))
            continue
        d = np.asarray(Ws.sum(axis=1)).ravel() + 1e-12
        Dm = sparse.diags(1 / np.sqrt(d))
        Nm = Dm @ Ws @ Dm
        try:
            _, vec = eigsh(Nm, k=2, which="LA", tol=1e-4, maxiter=5000,
                           v0=np.random.default_rng(0).random(len(nodes)))
            f = vec[:, 0] / np.sqrt(d)            # eigsh returns ascending: [:, 0] is 2nd largest
        except ArpackNoConvergence:
            f = np.random.default_rng(0).random(len(nodes))
            if info is not None:
                info["spectral_no_convergence"] = info.get("spectral_no_convergence", 0) + 1
        order = np.argsort(f)
        pos = np.empty(len(nodes), np.int64)
        pos[order] = np.arange(len(nodes))
        coo = sparse.triu(Ws).tocoo()
        lo, hi = np.minimum(pos[coo.row], pos[coo.col]), np.maximum(pos[coo.row], pos[coo.col])
        diff = np.zeros(len(nodes) + 1)
        np.add.at(diff, lo + 1, coo.data)
        np.add.at(diff, hi + 1, -coo.data)
        cut = np.cumsum(diff)[1:len(nodes)]      # cut[s-1]: weight across split after s nodes
        vol = np.cumsum(d[order])[:-1]
        ncut = cut / vol + cut / (d.sum() - vol)
        s_lo, s_hi = int(len(nodes) * min_frac), int(len(nodes) * (1 - min_frac))
        s = s_lo + int(np.argmin(ncut[s_lo - 1:s_hi])) if s_hi > s_lo else len(nodes) // 2
        stack += [nodes[order[:s]], nodes[order[s:]]]
    return out


# --------------------------------------------------------------------------- sinkhorn


def sinkhorn_marginals(compat: Compat, end_logodds: float = 0.0, tau: float = 1.0, k: int = 20,
                       iters: int = 50, noise: np.ndarray | None = None):
    """Balanced join marginals on the top-k candidates, in the log domain.

    Each node has an extra "no successor" option and an extra "no predecessor"
    option, both of log-odds `end_logodds`, so rows and columns sum to one
    including their slack. Returns (idx, P, P_end, P_start)."""
    idx, val = compat.candidates(k)
    valid = idx >= 0
    X = np.where(valid, val.astype(np.float64), -np.inf)
    if noise is not None:
        X = X + noise
    logK = (X - end_logodds) / tau
    n = compat.n
    cols = np.where(valid, idx, 0)
    log_r, log_c = np.zeros(n), np.zeros(n)
    for _ in range(iters):
        a = logK + log_c[cols]
        a = np.where(valid, a, -np.inf)
        m = np.maximum(a.max(axis=1), 0.0)
        log_r = -(m + np.log(np.exp(a - m[:, None]).sum(axis=1) + np.exp(-m)))
        b = np.where(valid, logK + log_r[:, None], -np.inf)
        cm = np.zeros(n)
        np.maximum.at(cm, cols[valid], b[valid])
        s = np.bincount(cols[valid], weights=np.exp(b[valid] - cm[cols[valid]]), minlength=n)
        log_c = -(cm + np.log(s + np.exp(-cm)))
    P = np.where(valid, np.exp(logK + log_r[:, None] + log_c[cols]), 0.0)
    return idx, P, np.exp(log_r), np.exp(log_c)


def assignment_decode(idx: np.ndarray, P: np.ndarray, p_end: np.ndarray,
                      p_start: np.ndarray) -> list[list[int]]:
    """Most probable successor function with free chain ends (sparse assignment);
    cycles are broken at their weakest join."""
    n = len(idx)
    eps = 1e-9
    r, c = np.nonzero((idx >= 0) & (P > 0))
    j = idx[r, c]
    w = -np.log(np.maximum(P[r, c], eps)) + 1e-3
    ar = np.arange(n)
    rows = np.concatenate([r, ar, n + ar, n + j])
    colz = np.concatenate([j, n + ar, ar, n + r])
    wts = np.concatenate([w, -np.log(np.maximum(p_end, eps)) + 1e-3,
                          -np.log(np.maximum(p_start, eps)) + 1e-3, np.full(len(r), 1e-3)])
    B = sparse.coo_matrix((wts, (rows, colz)), shape=(2 * n, 2 * n)).tocsr()
    B.sum_duplicates()
    _, match = min_weight_full_bipartite_matching(B)
    succ = np.where(match[:n] < n, match[:n], -1)
    strength = np.zeros(n)
    lookup = {(a, b): p for a, b, p in zip(r, j, P[r, c])}
    for a in range(n):
        if succ[a] >= 0:
            strength[a] = lookup.get((a, int(succ[a])), 0.0)
    pred = np.full(n, -1)
    pred[succ[succ >= 0]] = np.nonzero(succ >= 0)[0]
    # break cycles: walk each unvisited cycle, cut its weakest edge
    seen = np.zeros(n, bool)
    for s in range(n):
        if seen[s] or pred[s] < 0:
            continue
        cyc, x = [], s
        while x >= 0 and not seen[x]:
            seen[x] = True
            cyc.append(x)
            x = succ[x]
        if x == s:                                   # closed cycle
            weakest = min(cyc, key=lambda a: strength[a])
            pred[succ[weakest]] = -1
            succ[weakest] = -1
    chains = []
    for s in range(n):
        if pred[s] >= 0:
            continue
        chain = [s]
        while succ[chain[-1]] >= 0:
            chain.append(int(succ[chain[-1]]))
        chains.append(chain)
    return chains


def path_score(compat: Compat, chains: list[list[int]], break_logodds: float) -> float:
    a = np.array([x for c in chains for x in c[:-1]], np.int64)
    b = np.array([x for c in chains for x in c[1:]], np.int64)
    return float((compat.value(a, b) - break_logodds).sum()) if len(a) else 0.0


def sinkhorn_cover(compat: Compat, break_logodds: float = 0.0, tau: float = 0.5, k: int = 20,
                   samples: int = 0, seed: int = 0, orient=None) -> list[list[int]]:
    """Gumbel-Sinkhorn path cover: sample 0 is noise-free; with `samples` > 0 extra
    Gumbel-perturbed decodings are tried and the best by summed log-odds is kept."""
    rng = np.random.default_rng(seed)
    best, best_score = None, -np.inf
    for s in range(samples + 1):
        noise = None if s == 0 else rng.gumbel(size=compat.candidates(k)[0].shape) * tau
        idx, P, pe, ps = sinkhorn_marginals(compat, break_logodds, tau, k, noise=noise)
        if compat.flips:
            cc = Compat.from_topk(idx, np.log(np.maximum(P, 1e-30)), flips=True)
            chains = greedy_sparse(cc, np.log(0.05), k, orient)
        else:
            chains = assignment_decode(idx, P, pe, ps)
        score = path_score(compat, chains, break_logodds)
        if score > best_score:
            best, best_score = chains, score
    return best


# --------------------------------------------------------------------------- confidence


def join_confidence(compat: Compat, joins: np.ndarray, kind: str = "sinkhorn",
                    break_logodds: float = 0.0, k: int = 20) -> np.ndarray:
    """Confidence in each join (rows of `joins` = (i, j) nodes) for human review."""
    if len(joins) == 0:
        return np.zeros(0)
    i, j = joins[:, 0], joins[:, 1]
    idx, val = compat.candidates(k)
    if kind == "sinkhorn":
        _, P, _, _ = sinkhorn_marginals(compat, break_logodds, 1.0, k)
        hit = idx[i] == j[:, None]
        return np.where(hit, P[i], 0.0).max(axis=1)
    # margin over the best alternative successor of i and predecessor of j
    lij = compat.value(i, j)
    alt_succ = np.where(idx[i] == j[:, None], -np.inf, val[i]).max(axis=1)
    r, c = np.nonzero(idx >= 0)
    col_best = np.full((compat.n, 2), -np.inf)          # best two predecessors per node
    v, t = val[r, c].astype(np.float64), idx[r, c]
    o = np.lexsort((-v, t))
    t, v, src = t[o], v[o], r[o]
    first = np.r_[True, t[1:] != t[:-1]]
    col_best[t[first], 0] = v[first]
    second = np.r_[False, ~first[1:]] & np.r_[False, first[:-1]]
    col_best[t[second], 1] = v[second]
    best_src = np.full(compat.n, -1)
    best_src[t[first]] = src[first]
    alt_pred = np.where(best_src[j] == i, col_best[j, 1], col_best[j, 0])
    alt = np.maximum(np.maximum(alt_succ, alt_pred), break_logodds)
    return 1 / (1 + np.exp(-(lij - alt)))


# --------------------------------------------------------------------------- posterior


def _rhat(traces: np.ndarray) -> float:
    """Gelman-Rubin potential scale reduction of [chains, samples] traces."""
    m, n = traces.shape
    if m < 2 or n < 2:
        return float("nan")
    w = traces.var(axis=1, ddof=1).mean()
    b = n * traces.mean(axis=1).var(ddof=1)
    if w <= 0:
        return 1.0
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))


def mcmc_marginals(L: np.ndarray, inits: list[list[int]], flips: bool = False,
                   steps: int = 30000, temperature: float = 1.0, burn: float = 0.4,
                   thin: int = 5, seed: int = 0) -> dict:
    """Posterior over the order of one page (or cluster) by Metropolis sampling.

    Target: P(order) ∝ exp(sum of log-odds over its joins / T). Since every
    order of a page has the same number of joins, a constant shift of the
    log-odds (the prior) cancels, so calibrated pairwise log-odds give the
    posterior at T = 1. Symmetric moves: segment reversal (with flips: the
    segment is also turned, i.e. its mirror), segment relocation, swap of two
    pieces, and (flips) turning one piece. One chain per entry of `inits`.

    Returns marginals M[i, j] = P(j directly follows i), the posterior mass of
    each init order, a per-page entropy bound sum_i H(M[i, :]) (nats; an upper
    bound on the entropy of the order), R-hat of the log-score, acceptance."""
    rng = np.random.default_rng(seed)
    m = len(L)
    Lt = np.where(np.isfinite(L), L, -1e4).astype(np.float64) / temperature
    counts = np.zeros((m, m))
    n_keep = 0
    traces, accepts = [], 0
    hits = np.zeros(len(inits))
    init_keys = [tuple(x) for x in inits]
    keep_from = int(steps * burn)
    for init in inits:
        p = np.array(init)
        n = len(p)
        score = Lt[p[:-1], p[1:]].sum()
        trace = []
        for t in range(steps):
            move = rng.integers(4 if flips else 3)
            a, b = sorted(rng.choice(n + 1, 2, replace=False))      # segment p[a:b], b > a
            if move == 0:                                            # reverse (mirror) segment
                seg = p[a:b][::-1] ^ 1 if flips else p[a:b][::-1]
                q = np.concatenate([p[:a], seg, p[b:]])
            elif move == 1:                                          # relocate segment
                rest = np.concatenate([p[:a], p[b:]])
                k = rng.integers(len(rest) + 1)
                q = np.concatenate([rest[:k], p[a:b], rest[k:]])
            elif move == 2:                                          # swap two pieces
                q = p.copy()
                i, j = rng.choice(n, 2, replace=False)
                q[i], q[j] = q[j], q[i]
            else:                                                    # turn one piece
                q = p.copy()
                q[rng.integers(n)] ^= 1
            new = Lt[q[:-1], q[1:]].sum()
            if np.log(rng.random()) < new - score:
                p, score = q, new
                accepts += 1
            if t >= keep_from and t % thin == 0:
                np.add.at(counts, (p[:-1], p[1:]), 1)
                n_keep += 1
                trace.append(score)
                key = tuple(p)
                for c, k0 in enumerate(init_keys):
                    hits[c] += key == k0
        traces.append(trace)
    M = counts / max(n_keep, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(M > 0, M * np.log(M), 0.0))
    return {"marginals": M, "init_mass": hits / max(n_keep, 1), "entropy_bound": float(H),
            "rhat": _rhat(np.array(traces) * temperature), "accept": accepts / (steps * len(inits))}


def page_posterior(L: np.ndarray, flips: bool = False, steps: int = 30000, n_chains: int = 4,
                   time_limit: float = 5.0, seed: int = 0, orient=None,
                   temperature: float = 1.0) -> dict:
    """TSP order of one page plus MCMC join marginals seeded from it (chain 0 and
    1 from the TSP order, 2 from greedy, the rest from random orders)."""
    t = time.time()
    tsp = tsp_paths(L, flips, None, "lkh", time_limit, seed, orient)
    tsp = [x for c in tsp for x in c]
    C = Compat.from_dense(L, flips)
    gr = join_all(C, greedy_dense(C, NEG))
    rng = np.random.default_rng(seed)
    inits = [tsp, tsp, gr]
    while len(inits) < n_chains:
        perm = rng.permutation(len(L) // 2 if flips else len(L))
        inits.append(list(2 * perm) if flips else list(perm))
    post = mcmc_marginals(L, inits[:n_chains], flips, steps, temperature, seed=seed)
    post["order"] = tsp
    post["map_mass"] = float(post["init_mass"][0])     # chains 0, 1 count the same order
    joins = list(zip(tsp, tsp[1:]))
    post["join_marginals"] = [float(post["marginals"][a, b]) for a, b in joins]
    post["expected_wrong_joins"] = float(sum(1 - x for x in post["join_marginals"]))
    post["seconds"] = time.time() - t
    return post


def review_order(marginal: np.ndarray, margin: np.ndarray, method: str = "margin",
                 resolution: float = 0.01) -> np.ndarray:
    """Order in which a person should check joins, most doubtful first.

    Default "margin" (lowest margin confidence first): chosen under the amended
    protocol (docs/evaluation_protocol.md, "Review-queue rule") by the smallest
    review share at 99.9% join precision on the pooled development joins of D3
    and the Serbian dev set (runs/deep/sr_dev_4mm): margin 66.8%, MCMC with
    margin tie-break 72.1%, rank average 75.3%, MCMC alone 82.7%.
    Other rules: "mcmc" (posterior marginal only), "tiebreak" (lowest marginal
    first, marginals equal to within `resolution` broken by margin), and
    "rank_average" (sum of both ranks; the earlier choice, made on D3 at 99%)."""
    marginal, margin = np.asarray(marginal, float), np.asarray(margin, float)
    if method == "margin":
        return np.argsort(margin, kind="stable")
    if method == "mcmc":
        return np.argsort(marginal, kind="stable")
    if method == "rank_average":
        score = np.argsort(np.argsort(marginal, kind="stable")) + np.argsort(np.argsort(margin, kind="stable"))
        return np.argsort(score, kind="stable")
    if method == "tiebreak":
        return np.lexsort((margin, np.floor(marginal / resolution)))
    raise ValueError(method)


def review_budget(order: np.ndarray, ok: np.ndarray, target: float) -> float:
    """Share of joins checked (in `order`, each wrong join found is fixed) before
    join precision reaches `target`."""
    okk = np.asarray(ok, bool)[order]
    prec = (okk.sum() + np.r_[0, np.cumsum(~okk)]) / len(okk)
    hit = np.nonzero(prec >= target)[0]
    return (hit[0] if len(hit) else len(okk)) / len(okk)


# --------------------------------------------------------------------------- top level


@dataclass
class Settings:
    method: str = "tsp"                 # tsp | greedy | sinkhorn
    break_logodds: float = 0.0          # mixed: joins below this are cut (chain ends)
    strategy: str = "auto"              # tsp, mixed: single | cluster | auto
    backend: str = "lkh"                # tsp: lkh | ortools
    max_cluster: int = 1000             # pieces per cluster (strategy cluster)
    time_limit: float = 30.0            # seconds per TSP solve
    k: int = 20                         # candidate list length
    tau: float = 0.5                    # sinkhorn temperature
    samples: int = 0                    # extra Gumbel samples
    confidence: str = "sinkhorn"        # sinkhorn | margin | mcmc (per-chain posterior)
    fragment_logodds: float | None = None   # fragments: None = mutual best pairs, else greedy level
    temperature: float = 1.0            # mcmc confidence: posterior temperature (fit per compat source;
                                        # 0.7 calibrates the hand-crafted log-odds on D2, holds on D3)
    sinkhorn_with_flips: bool = False   # sinkhorn is refused when flips are possible (it fell
                                        # to 0.505 neighbour accuracy at 50k flipped strips)
    cue_weight: float = 0.5             # page cues: log-odds per squared standardised distance
    orient_weight: float = 0.5          # flips: add w * (orient_i + orient_j) / 2 to each join
    seed: int = 0


def mutual_best_fragments(compat: Compat, k: int = 20, orient=None) -> list[list[int]]:
    """Chains of mutual best pairs: j is i's best successor and i is j's best
    predecessor (among top-k candidates). Parameter-free, high precision."""
    idx, val = compat.candidates(k)
    r, c = np.nonzero(idx >= 0)
    j, v = idx[r, c], val[r, c].astype(np.float64)
    o = np.lexsort((-v, j))
    first = np.r_[True, j[o][1:] != j[o][:-1]]
    best_pred = np.full(compat.n, -1)
    best_pred[j[o][first]] = r[o][first]
    best_succ = idx[:, 0]
    mutual = (best_succ >= 0) & (best_pred[np.maximum(best_succ, 0)] == np.arange(compat.n))
    midx = np.where(mutual, best_succ, -1)[:, None]
    mval = np.where(mutual, val[:, 0], -np.inf)[:, None]
    mc = Compat.from_topk(midx, mval, compat.floor, compat.flips)
    return greedy_sparse(mc, NEG, 1, orient)


def _weak_level(compat: Compat, k: int, q: float = 25) -> float:
    """A data-driven 'weak join' log-odds: the q-th percentile of each node's best score."""
    best = compat.candidates(k)[1][:, 0]
    return float(np.percentile(best[np.isfinite(best)], q))


def _cluster_solve(compat: Compat, s: Settings, timing: dict) -> list[list[int]]:
    """Cluster first (spectral on Sinkhorn affinity), TSP per cluster cut at weak
    joins, then chains merged across cluster borders by chain-level greedy."""
    t = time.time()
    W = affinity(compat, min(s.k, 10))
    # GTSP clusters cost ~4x an ATSP of the same size (views + Noon-Bean), so keep them smaller
    clusters = spectral_clusters(W, s.max_cluster // 3 if compat.flips else s.max_cluster, info=timing)
    timing["cluster"] = timing.get("cluster", 0) + time.time() - t
    timing["n_clusters"] = len(clusters)
    t = time.time()
    cut = max(s.break_logodds, _weak_level(compat, s.k))
    chains = []
    for cl in clusters:
        nodes = np.sort(np.concatenate([2 * cl, 2 * cl + 1])) if compat.flips else np.sort(cl)
        for p in tsp_paths(compat.sub(nodes), compat.flips, cut, s.backend, s.time_limit, s.seed):
            chains.append([int(nodes[x]) for x in p])
    timing["cluster_tsp"] = timing.get("cluster_tsp", 0) + time.time() - t
    t = time.time()
    cc, expand = contract(compat, chains, s.k)          # merge across cluster borders
    merged = expand(greedy(cc, s.break_logodds, None, s.k))
    timing["merge"] = timing.get("merge", 0) + time.time() - t
    return merged


def _tsp_mixed(compat: Compat, s: Settings, orient, timing: dict) -> list[list[int]]:
    strategy = s.strategy
    if strategy == "auto":
        strategy = "single" if compat.n <= DENSE_MAX else "cluster"
    if strategy == "single" and compat.n <= DENSE_MAX:
        return tsp_paths(compat.sub(np.arange(compat.n)), compat.flips, s.break_logodds,
                         s.backend, s.time_limit, s.seed, orient)
    # contract reliable fragments first (mutual best pairs, or greedy above a level)
    t = time.time()
    frags = (mutual_best_fragments(compat, s.k, orient) if s.fragment_logodds is None
             else greedy(compat, s.fragment_logodds, orient, s.k))
    cc, expand = contract(compat, frags, s.k)
    if compat.flips and orient is not None and s.orient_weight:
        # a fragment's orientation evidence is that of all its strips: the end strips are
        # already in the contracted joins, so add the interior ones as a unary term
        o = np.asarray(orient, np.float64)
        inner = np.array([sum(o[x] for x in c[1:-1]) for c in frags])
        oc = np.empty(cc.n)
        oc[0::2], oc[1::2] = inner, -inner
        cc = with_orientation(cc, oc, s.orient_weight)
    timing["fragments"] = time.time() - t
    timing["n_fragments"] = len(frags)
    if strategy == "single":
        if cc.n > DENSE_MAX:
            raise ValueError(f"{cc.n} fragment nodes: too many for one dense solve; "
                             f"use strategy=cluster")
        paths = tsp_paths(cc.sub(np.arange(cc.n)), compat.flips, s.break_logodds, s.backend,
                          s.time_limit, s.seed)
    else:
        paths = _cluster_solve(cc, s, timing)
    out = expand(paths)
    if compat.flips:
        # turn each chain upright on its own evidence before any concatenation: joining
        # chains at near-floor scores must not decide their orientation
        out = [_orient_chain(c, orient) for c in out]
    if s.break_logodds <= compat.floor:                  # no cuts wanted: one chain
        out = [concat_chains(compat, out) if compat.flips else join_all(compat, out, orient)]
    return out


def concat_chains(compat: Compat, chains: list[list[int]]) -> list[int]:
    """Concatenate chains in their given orientation, best end-to-start joins first."""
    if len(chains) <= 1 or len(chains) > DENSE_MAX:
        return [x for c in chains for x in c]
    first = np.array([c[0] for c in chains])
    last = np.array([c[-1] for c in chains])
    Lc = np.array([compat.value(np.full(len(first), a), first) for a in last], np.float32)
    np.fill_diagonal(Lc, -np.inf)
    order = greedy(Compat(len(chains), dense=Lc, floor=compat.floor), NEG)
    return [x for o in order for k in o for x in chains[k]]


def with_orientation(compat: Compat, orient, weight: float) -> Compat:
    """Fold per-view orientation log-odds into the join scores, so that order and
    orientation are decided together (a mirror-consistent unary term: a join of
    two upright views gains, an upright-to-upside-down join pays)."""
    if not compat.flips or orient is None or weight == 0:
        return compat
    o = np.asarray(orient, np.float32) * (weight / 2)
    if compat.is_dense:
        return Compat(compat.n, dense=compat.dense + o[:, None] + o[None, :],
                      floor=compat.floor, flips=True)
    idx = compat.idx
    val = np.where(idx >= 0, compat.val + o[:, None] + o[np.maximum(idx, 0)], -np.inf)
    return Compat.from_topk(idx, val, compat.floor, True)


def order_nodes(compat: Compat, s: Settings, mixed: bool = True, orient=None,
                timing: dict | None = None) -> list[list[int]]:
    """Chains of nodes (views with flips). mixed=False returns exactly one chain."""
    timing = {} if timing is None else timing
    t = time.time()
    if s.method == "sinkhorn" and compat.flips and not s.sinkhorn_with_flips:
        raise ValueError("sinkhorn is not reliable when pieces may be upside down; use tsp "
                         "(GTSP) or greedy, or set sinkhorn_with_flips=True to override")
    compat = with_orientation(compat, orient, s.orient_weight)
    if not mixed:
        if s.method == "tsp":
            chains = tsp_paths(compat.sub(np.arange(compat.n)), compat.flips, None, s.backend,
                               s.time_limit, s.seed, orient)
        elif s.method == "greedy":
            chains = greedy(compat, NEG, orient, s.k)
        elif s.method == "sinkhorn":
            chains = sinkhorn_cover(compat, compat.floor, s.tau, s.k, s.samples, s.seed, orient)
        else:
            raise ValueError(s.method)
        chain = join_all(compat, chains, orient)
        out = [_orient_chain(chain, orient) if compat.flips else chain]
    elif s.method == "greedy":
        out = greedy(compat, s.break_logodds, orient, s.k)
    elif s.method == "sinkhorn":
        end = max(s.break_logodds, compat.floor)
        out = sinkhorn_cover(compat, end, s.tau, s.k, s.samples, s.seed, orient)
        if s.break_logodds <= compat.floor:          # no cuts wanted: one chain
            out = [join_all(compat, out, orient)]
        if compat.flips:
            out = [_orient_chain(c, orient) for c in out]
    elif s.method == "tsp":
        out = _tsp_mixed(compat, s, orient, timing)
    else:
        raise ValueError(s.method)
    timing["order"] = time.time() - t
    return out


def chain_marginals(compat: Compat, chains: list[list[int]], seed: int = 0,
                    steps: int = 30000, max_len: int = 400, temperature: float = 1.0) -> np.ndarray:
    """Posterior join marginals per chain (each chain treated as one page, MCMC
    over its own pieces, chains 0-1 seeded from the solver's order, 2-3 random).
    Chains of < 4 pieces or > max_len pieces fall back to Sinkhorn marginals."""
    out = []
    for c in chains:
        if len(c) < 2:
            continue
        if not (4 <= len(c) <= max_len):
            j = np.array(list(zip(c, c[1:])))
            out += join_confidence(compat, j, "sinkhorn", compat.floor).tolist()
            continue
        nodes = np.array(sorted(set(c) | ({v ^ 1 for v in c} if compat.flips else set())))
        local = {v: k for k, v in enumerate(nodes)}
        L = compat.sub(nodes)
        init = [local[v] for v in c]
        rng = np.random.default_rng(seed)
        rand = [local[v] for v in rng.permutation(c)]
        post = mcmc_marginals(L, [init, init, rand, list(rng.permutation(rand))], compat.flips,
                              steps, temperature, seed=seed)
        out += [float(post["marginals"][a, b]) for a, b in zip(init, init[1:])]
    return np.array(out)


def to_solution(ids: list[str], compat: Compat, chains: list[list[int]], s: Settings) -> Solution:
    flips = compat.flips
    name = (lambda v: ids[v // 2]) if flips else (lambda v: ids[v])
    joins = np.array([(a, b) for c in chains for a, b in zip(c, c[1:])], np.int64).reshape(-1, 2)
    if s.confidence == "mcmc":
        conf = chain_marginals(compat, chains, s.seed, temperature=s.temperature)
    else:
        conf = join_confidence(compat, joins, s.confidence, s.break_logodds, s.k)
    return Solution(
        chains=[[name(v) for v in c] for c in chains],
        flipped=[ids[v // 2] for c in chains for v in c if flips and v % 2],
        joins=[(name(int(a)), name(int(b)), float(p)) for (a, b), p in zip(joins, conf)],
        provenance=provenance(s.confidence, s),
    )


def with_page_cues(compat: Compat, cues: np.ndarray, weight: float, q: float = 75) -> Compat:
    """Page-grouping cues (per piece: margin width, line pitch, x-height, paper
    tint, strip width...). Strips of one page share them, so a join pays
    weight * max(0, d2 - c), where d2 is the squared standardised cue distance of
    the two pieces and c its q-th percentile over each strip's best-scoring
    successor (mostly true neighbours, so ordinary same-page variation is free).
    Edge scores alone chain pages together through blank margins; this keeps a
    join between unlike pages expensive even when both edges are blank. Missing
    cues (NaN) count as no difference."""
    if cues is None or weight == 0:
        return compat
    F = np.asarray(cues, np.float64)
    F = (F - np.nanmedian(F, axis=0)) / (np.nanstd(F, axis=0) + 1e-9)
    if compat.flips:
        F = np.repeat(F, 2, axis=0)

    def d2(i, j):
        d = np.nan_to_num(F[i] - F[j], nan=0.0)
        return np.minimum((d * d).sum(axis=-1), 25.0)

    best = compat.candidates(1)[0][:, 0]
    ok = best >= 0
    c = float(np.percentile(d2(np.nonzero(ok)[0], best[ok]), q)) if ok.any() else 0.0
    if compat.is_dense and compat.n <= 6000:
        D = np.stack([d2(np.full(compat.n, i), np.arange(compat.n)) for i in range(compat.n)])
        return Compat(compat.n, dense=compat.dense - (weight * np.maximum(D - c, 0)).astype(np.float32),
                      floor=compat.floor, flips=compat.flips)
    if compat.is_dense:
        compat = Compat.from_topk(*compat.candidates(50), compat.floor, compat.flips)
    idx = compat.idx
    rows = np.repeat(np.arange(compat.n), idx.shape[1])
    p = weight * np.maximum(d2(rows, np.maximum(idx.ravel(), 0)) - c, 0).reshape(idx.shape)
    val = np.where(idx >= 0, compat.val - p, -np.inf)
    return Compat.from_topk(idx, val, compat.floor, compat.flips)


def reverse_signatures(S: np.ndarray, lengths: np.ndarray | None = None) -> np.ndarray:
    """Signatures read backwards (the strip turned 180°). Each row is reversed within
    its own length (bins), padding stays at the end; without lengths, the whole row
    (right only if every strip is as long as the padded vector)."""
    if lengths is None:
        return S[:, ::-1]
    lengths = np.clip(np.rint(lengths).astype(int), 0, S.shape[1])
    R = np.zeros_like(S)
    for k, n in enumerate(lengths):
        R[k, :n] = S[k, :n][::-1]
    return R


def _sig_sim(A: np.ndarray, B: np.ndarray, shift: int, mirror: bool = False,
             B_rev: np.ndarray | None = None) -> np.ndarray:
    """Best cosine over small shifts; with mirror, also against B read backwards
    (a fragment that is upside down relative to the other; B_rev, default B[:, ::-1])."""
    best = np.full((len(A), len(B)), -1.0)
    for Bx in ([B, B[:, ::-1] if B_rev is None else B_rev] if mirror else [B]):
        for d in range(-shift, shift + 1):
            best = np.maximum(best, A @ np.roll(Bx, d, axis=1).T)
    return best


def group_pages(chains: list[list[int]], signatures: np.ndarray, widths: np.ndarray | None = None,
                page_width: float | None = None, min_sim: float = 0.2, shift: int = 3,
                slack: float = 1.05, mirror: bool = False,
                lengths: np.ndarray | None = None) -> list[list[int]]:
    """Group chains (page fragments) into pages by a page-level signature.

    signatures: one unit vector per node (piece), e.g. the ink profile along
    the strip: every strip of a vertically shredded page crosses the same text
    lines, so same-page strips share it whether or not they touch (on the
    Serbian 4 mm set a strip's most similar strip is on its own page 96% of the
    time). A fragment's signature is the width-weighted mean of its strips'.
    Average-linkage agglomeration merges the most similar groups while the
    similarity is >= min_sim and, if widths and the page width are known, the
    merged width fits on one page (sum of widths <= slack * page_width).
    lengths: each node's signature length in bins (padding excluded); with mirror,
    a fragment is read backwards within its width-weighted mean length.
    Returns groups as lists of chain indices."""
    S = np.asarray(signatures, np.float64)
    w = np.ones(len(S)) if widths is None else np.asarray(widths, np.float64)
    G = np.stack([(S[c] * w[c, None]).sum(0) for c in chains])
    G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-12
    gw = np.array([w[c].sum() for c in chains])
    lens = None if lengths is None else np.asarray(lengths, np.float64)
    gl = None if lens is None else np.array([(lens[c] * w[c]).sum() for c in chains]) / gw
    rev = lambda g, k: reverse_signatures(g, None if gl is None else gl[k])
    members = [[k] for k in range(len(chains))]
    alive = np.ones(len(chains), bool)
    R = rev(G, slice(None))
    M = _sig_sim(G, G, shift, mirror, R)
    np.fill_diagonal(M, -np.inf)
    cap = None if (widths is None or page_width is None) else slack * page_width
    while True:
        Mm = M.copy()
        Mm[~alive] = -np.inf
        Mm[:, ~alive] = -np.inf
        if cap is not None:
            Mm[gw[:, None] + gw[None, :] > cap] = -np.inf
        a, b = np.unravel_index(np.argmax(Mm), Mm.shape)
        if not np.isfinite(Mm[a, b]) or Mm[a, b] < min_sim:
            break
        members[a] += members[b]
        alive[b] = False
        Gb = G[b]
        if mirror and _sig_sim(G[a:a + 1], R[b:b + 1], shift)[0, 0] > _sig_sim(G[a:a + 1], Gb[None], shift)[0, 0]:
            Gb = R[b]                           # align b's reading direction with a's before averaging
        G[a] = G[a] * gw[a] + Gb * gw[b]
        if gl is not None:
            gl[a] = (gl[a] * gw[a] + gl[b] * gw[b]) / (gw[a] + gw[b])
        gw[a] += gw[b]
        G[a] /= np.linalg.norm(G[a]) + 1e-12
        R[a] = rev(G[a:a + 1], slice(a, a + 1))[0]
        row = _sig_sim(G[a:a + 1], G, shift, mirror, R)[0]
        M[a], M[:, a] = row, row
        M[a, a] = -np.inf
    return [members[k] for k in np.nonzero(alive)[0]]


def solve_pages(ids: list[str], L, signatures: np.ndarray, settings: Settings | None = None,
                widths: np.ndarray | None = None, page_width: float | None = None,
                min_sim: float = 0.2, allow_flips: bool = False, orient=None,
                lengths: np.ndarray | None = None) -> Solution:
    """Mixed pile with page grouping: (1) ordered fragments from the solver with
    its break cost, (2) fragments grouped into pages by signature (group_pages),
    (3) the fragments of each page ordered by one TSP over them (no cut; GTSP
    with flips), so each page comes out as one chain. signatures and widths are
    per piece; with flips a view's signature is its piece's read backwards when
    turned, and fragments are compared in both reading directions. lengths: each
    piece's signature length in bins (padding excluded), so that a turned piece is
    read backwards within its own length; needed when strip lengths differ."""
    s = settings or Settings()
    compat = _as_compat(L, allow_flips)
    frags = order_nodes(compat, s, mixed=True, orient=orient)
    S = np.asarray(signatures, np.float64)
    W = None if widths is None else np.asarray(widths, np.float64)
    lens = None if lengths is None else np.asarray(lengths, np.float64)
    if allow_flips:
        S = np.stack([S, reverse_signatures(S, lens)], axis=1).reshape(2 * len(S), -1)
        W = None if W is None else np.repeat(W, 2)
        lens = None if lens is None else np.repeat(lens, 2)
    groups = group_pages(frags, S, W, page_width, min_sim, mirror=allow_flips, lengths=lens)
    chains = []
    for g in groups:
        sub = [frags[k] for k in g]
        if len(sub) == 1:
            chains.append(sub[0])
            continue
        cc, expand = contract(compat, sub, s.k)
        D = cc.sub(np.arange(cc.n))
        path = expand(tsp_paths(D, allow_flips, None, s.backend, min(s.time_limit, 5), s.seed))[0]
        chains.append(_orient_chain(path, orient) if allow_flips else path)
    return to_solution(ids, compat, chains, s)


def global_solve(ids: list[str], L, allow_flips: bool = False, settings: Settings | None = None,
                 mixed: bool = True, orient: np.ndarray | None = None,
                 timing: dict | None = None, page_cues: np.ndarray | None = None) -> Solution:
    """Order pieces from a compatibility matrix (dense array or Compat).
    page_cues: optional per-piece layout descriptors (see with_page_cues)."""
    s = settings or Settings()
    compat = _as_compat(L, allow_flips)
    expected = 2 * len(ids) if allow_flips else len(ids)
    if compat.n != expected:
        raise ValueError(f"compat has {compat.n} nodes, expected {expected}")
    if page_cues is not None:
        compat = with_page_cues(compat, page_cues, s.cue_weight)
    chains = order_nodes(compat, s, mixed, orient, timing)
    return to_solution(ids, compat, chains, s)


# --------------------------------------------------------------------------- synthetic


def synthetic_truth(page_sizes: list[int], rng: np.random.Generator, flip_prob: float = 0.0):
    """Ground truth for pages of the given sizes, pieces shuffled."""
    n = sum(page_sizes)
    perm = rng.permutation(n)
    ids = [f"s{k:06d}" for k in range(n)]
    pieces, pages, chains, pos = {}, {}, [], 0
    flipped = rng.random(n) < flip_prob
    for p, size in enumerate(page_sizes):
        members = [int(x) for x in perm[pos:pos + size]]
        pos += size
        pid = f"D{p:05d}/p0"
        for r, m in enumerate(members):
            pieces[ids[m]] = PieceTruth(ids[m], pid.split("/")[0], pid, r, size, bool(flipped[m]),
                                        0.0, 0.0, 0.0, "unknown", "unknown", 0.1)
        pages[pid] = PageTruth(pid, pid.split("/")[0], "", 100, 100, [ids[m] for m in members])
        chains.append(members)
    return ids, GroundTruth(1, pieces, pages), chains, flipped


def _rank_sample(rng, size, p_top1: float, tail: str, n_cand: int, tail_mean: float) -> np.ndarray:
    """1-based rank of the true successor: 1 with prob p_top1, otherwise from the tail
    ("geometric": near misses, mean tail_mean beyond 1; "uniform": anywhere)."""
    r = np.ones(size, np.int64)
    miss = rng.random(size) >= p_top1
    if tail == "geometric":
        r[miss] = 1 + rng.geometric(1 / tail_mean, miss.sum())
    else:
        r[miss] = rng.integers(2, n_cand + 1, miss.sum())
    return np.minimum(r, n_cand)


def _add_hubs(L: np.ndarray, sd: float, rng, flips: bool) -> np.ndarray:
    if sd <= 0:
        return L
    b = rng.normal(0, sd, len(L) // 2 if flips else len(L))
    if flips:
        b = np.repeat(b, 2)
    # a strip's bias applies to its joins on both sides; per piece, so mirrors stay equal
    return (L + b[:, None] + b[None, :]).astype(np.float32)


def binormal_mu(p_top1: float, n_impostors: int) -> float:
    """Separation mu with P(N(mu,1) beats n_impostors N(0,1) draws) = p_top1."""
    from scipy.optimize import brentq
    from scipy.stats import norm

    x = np.linspace(-8, 30, 8001)

    def p(mu):
        return float(np.trapezoid(norm.pdf(x - mu) * norm.cdf(x) ** n_impostors, x))

    return brentq(lambda mu: p(mu) - p_top1, 0.0, 20.0)


def synthetic_compat(page_sizes: list[int], p_top1: float, tail: str = "geometric",
                     tail_mean: float = 3.0, seed: int = 0, topk: int | None = None,
                     flip_prob: float = 0.0, orient_strength: float = 1.0, hub_sd: float = 0.0):
    """Compatibility with a controlled rank distribution of each true successor.

    Impostor log-odds are iid N(0, 1) (shifted by -3); in each row with a true
    successor, its score is placed so that it ranks r-th, r ~ _rank_sample
    (tail "geometric" or "uniform"). tail="binormal" is the calibrated
    alternative: scores are exact log-likelihood ratios. hub_sd > 0 adds a
    per-strip bias to every score into and out of the strip (blank or ragged
    strips that match everything): it lowers top-1 but leaves every complete
    path's ranking unchanged, which is where global solvers win. With
    flips the matrix is over views and mirror-symmetric (L[i, j] = L[j^1, i^1]).
    topk: build the top-k sparse form directly (for 50k-strip runtime tests).
    Returns ids, Compat, GroundTruth, orient (views, flips only)."""
    rng = np.random.default_rng(seed)
    ids, gt, chains, flipped = synthetic_truth(page_sizes, rng, flip_prob)
    n = len(ids)
    flips = flip_prob > 0
    N = 2 * n if flips else n
    up = (2 * np.arange(n) + flipped) if flips else np.arange(n)     # upright node per piece
    succ = np.full(N, -1)
    for c in chains:
        for a, b in zip(c, c[1:]):
            succ[up[a]] = up[b]
            if flips:
                succ[up[b] ^ 1] = up[a] ^ 1
    orient = None
    if flips:
        o = rng.normal(orient_strength, 1.0, n)
        orient = np.empty(N)
        orient[up] = o
        orient[up ^ 1] = -o
    if tail == "binormal" and topk is None:
        # calibrated alternative: impostor scores x ~ N(0, 1), true ~ N(mu, 1), and L is
        # the exact log-likelihood ratio mu * x - mu^2 / 2 (rank follows from mu)
        mu = binormal_mu(p_top1, N - 2)
        X = rng.normal(0.0, 1.0, (N, N))
        if flips:
            ii, jj = np.triu_indices(N, 1)
            X[jj ^ 1, ii ^ 1] = X[ii, jj]
        rows = np.nonzero(succ >= 0)[0]
        if flips:
            rows = rows[np.isin(rows, up)]
        X[rows, succ[rows]] = rng.normal(mu, 1.0, len(rows))
        if flips:
            X[succ[rows] ^ 1, rows ^ 1] = X[rows, succ[rows]]
        L = (mu * X - mu * mu / 2 - np.log(N)).astype(np.float32)
        return ids, Compat.from_dense(_add_hubs(L, hub_sd, rng, flips), flips), gt, orient
    if topk is None:
        L = rng.normal(-3.0, 1.0, (N, N)).astype(np.float32)
        if flips:     # mirror symmetry: L[i, j] = L[j^1, i^1]
            ii, jj = np.triu_indices(N, 1)
            mi, mj = jj ^ 1, ii ^ 1
            L[mi, mj] = L[ii, jj]
        np.fill_diagonal(L, -np.inf)
        if flips:
            L[np.arange(N), np.arange(N) ^ 1] = -np.inf
        rows = np.nonzero(succ >= 0)[0]
        if flips:   # place each contact once, mirror it
            rows = rows[np.isin(rows, up)]
        ranks = _rank_sample(rng, len(rows), p_top1, tail, N - 2, tail_mean)
        for i, r in zip(rows, ranks):
            j = succ[i]
            row = L[i].copy()
            row[j] = -np.inf
            srt = np.sort(row[np.isfinite(row)])[::-1]
            hi = srt[r - 2] if r >= 2 else srt[0] + abs(rng.normal(0.5, 0.3))
            lo = srt[r - 1] if r - 1 < len(srt) else hi - 1
            L[i, j] = (hi + lo) / 2 if r >= 2 else hi
            if flips:
                L[j ^ 1, i ^ 1] = L[i, j]
        return ids, Compat.from_dense(_add_hubs(L, hub_sd, rng, flips), flips), gt, orient
    # sparse: top-k impostors from order statistics of N-2 normals, true succ inserted
    from scipy.stats import norm

    k = topk
    E = rng.exponential(size=(N, k + 1)).cumsum(axis=1)
    imp = (norm.isf(E / N) - 3.0).astype(np.float32)        # descending order statistics
    idx = rng.integers(0, N, (N, k + 1))
    ranks = _rank_sample(rng, N, p_top1, tail, N - 2, tail_mean)
    val = imp.copy()
    for_rows = np.nonzero((succ >= 0) & (ranks <= k))[0]
    for i in for_rows:
        r = ranks[i]
        val[i, r:] = imp[i, r - 1:-1]
        idx[i, r:] = idx[i, r - 1:-1].copy()
        val[i, r - 1] = (imp[i, r - 2] + imp[i, r - 1]) / 2 if r >= 2 else imp[i, 0] + 0.5
        idx[i, r - 1] = succ[i]
    floor = float(imp[:, -1].min())
    return ids, Compat.from_topk(idx[:, :k], val[:, :k], floor, flips), gt, orient


def compat_top1(compat: Compat, gt: GroundTruth, ids: list[str]) -> float:
    """Share of true pairs (i above j) where j is i's best-scoring successor."""
    from .evaluate import true_pairs

    pos = {p: k for k, p in enumerate(ids)}
    pairs = [(pos[a], pos[b]) for a, b in true_pairs(gt) if a in pos and b in pos]
    if not pairs:
        return float("nan")
    a = np.array([x for x, _ in pairs])
    b = np.array([y for _, y in pairs])
    if compat.flips:
        a = 2 * a + np.array([gt.pieces[ids[x]].flipped for x in a // 1])
        b = 2 * b + np.array([gt.pieces[ids[y]].flipped for y in b // 1])
    idx, _ = compat.candidates(1)
    return float(np.mean(idx[a, 0] == b))


# --------------------------------------------------------------------------- damage: missing strips


def drop_strips(ids: list[str], L: np.ndarray, gt: GroundTruth, frac: float, seed: int = 0,
                min_left: int = 2):
    """Remove a random share of pieces (as lost strips), keeping at least `min_left`
    per page. Returns ids, L restricted to the kept pieces, and the reduced truth
    (dropped strips become None in each page, so pairs across them are 'gap')."""
    rng = np.random.default_rng(seed)
    by_page: dict[str, list[str]] = {}
    for p in ids:
        by_page.setdefault(gt.pieces[p].page_id, []).append(p)
    drop = set()
    want = int(round(frac * len(ids)))
    order = list(rng.permutation(len(ids)))
    for k in order:
        if len(drop) >= want:
            break
        p = ids[k]
        page = by_page[gt.pieces[p].page_id]
        if sum(q not in drop for q in page) > min_left:
            drop.add(p)
    keep = [k for k, p in enumerate(ids) if p not in drop]
    pages = {pid: PageTruth(pg.page_id, pg.doc_id, pg.text, pg.height_px, pg.width_px,
                            [None if (x is None or x in drop) else x for x in pg.strip_ids])
             for pid, pg in gt.pages.items()}
    pieces = {p: t for p, t in gt.pieces.items() if p not in drop}
    missing = list(gt.missing) + [{"piece_id": p, "reason": "dropped"} for p in sorted(drop)]
    return [ids[k] for k in keep], L[np.ix_(keep, keep)], GroundTruth(gt.version, pieces, pages, missing), drop


def gap_flags(L: np.ndarray, chains: list[list[int]], widths: np.ndarray | None = None,
              page_width: float | None = None, gap_logodds: float | None = None,
              by_count: bool = True, min_fill: float = 0.6) -> dict:
    """'Likely gap after strip X' flags per chain, with an estimated count of
    missing strips.

    Where: joins whose log-odds is an outlier for this pile (below
    `gap_logodds`; default median - 2.5 robust sd of all chosen joins).
    How many: if strip widths and the page width are known (Serbian A4: 210 mm
    across the cuts), a chain that is at most one page is short by
    round((page_width - sum of widths) / median width) strips. That many of the
    weakest joins (by_count; else only outlier joins, up to the count) are
    flagged with one missing strip each;
    any remainder is 'unlocated' (often a lost first or last strip, or several
    strips at one gap). Without widths every outlier join counts one strip
    (a lower bound). Returns {"flags": [{chain, after, before, logodds, missing}],
    "chains": [{chain, est_missing, unlocated}]}."""
    joins = [(ci, a, b, float(L[a, b])) for ci, c in enumerate(chains) for a, b in zip(c, c[1:])]
    vals = np.array([v for *_, v in joins if np.isfinite(v)])
    if gap_logodds is None and len(vals):
        med = float(np.median(vals))
        gap_logodds = med - 2.5 * 1.4826 * float(np.median(np.abs(vals - med)) + 1e-9)
    med_w = float(np.median(widths)) if widths is not None else None
    flags, summary = [], []
    for ci, c in enumerate(chains):
        cj = sorted([j for j in joins if j[0] == ci], key=lambda j: j[3])
        low = [j for j in cj if not (j[3] >= gap_logodds)]
        est, unlocated = None, 0
        if widths is not None and page_width is not None:
            total = float(np.sum(widths[c]))
            # only chains that look like one whole page: shorter chains are
            # fragments, and their width deficit says nothing about gaps
            if min_fill * page_width <= total <= page_width * 1.02:
                est = max(0, int(round((page_width - total) / med_w)))
                # by_count: the width deficit says how many are missing, so flag that
                # many of the weakest joins (D3: better recall at similar precision);
                # otherwise only outlier joins, up to the count
                low = (cj if by_count else low)[:est]
                unlocated = est - len(low)
        flags += [dict(chain=ci, after=a, before=b, logodds=v, missing=1) for _, a, b, v in low]
        summary.append(dict(chain=ci, est_missing=est if est is not None else len(low),
                            unlocated=unlocated, width_based=est is not None))
    return {"flags": flags, "chains": summary, "gap_logodds": gap_logodds}


# --------------------------------------------------------------------------- damage: duplicates


def add_twins(ids: list[str], L: np.ndarray, gt: GroundTruth, page_frac: float,
              noise: float = 0.3, seed: int = 0):
    """Simulate photocopies shredded with the original (same cut positions): each
    chosen page gets a twin page whose strips repeat the original's
    compatibility (plus N(0, noise)). A strip and its twin never join.
    Returns ids, L, truth, and content key per piece (page, strip index)."""
    rng = np.random.default_rng(seed)
    pages = sorted(gt.pages)
    chosen = set(rng.choice(pages, int(round(page_frac * len(pages))), replace=False).tolist())
    pos = {p: k for k, p in enumerate(ids)}
    new_ids, orig = list(ids), list(range(len(ids)))
    pieces, pg_out = dict(gt.pieces), dict(gt.pages)
    twin_of = {}
    for pid in sorted(chosen):
        pg = gt.pages[pid]
        cid = f"{pid}#copy"
        strip_ids = []
        for x in pg.strip_ids:
            if x is None:
                strip_ids.append(None)
                continue
            y = f"{x}c"
            t = gt.pieces[x]
            pieces[y] = PieceTruth(y, t.doc_id, cid, t.strip_index, t.n_strips, t.flipped, t.skew_deg,
                                   t.y_top, t.y_bottom, t.top_edge, t.bottom_edge, t.ink_fraction)
            new_ids.append(y)
            orig.append(pos[x])
            twin_of[y], twin_of[x] = x, y
            strip_ids.append(y)
        pg_out[cid] = PageTruth(cid, pg.doc_id, pg.text, pg.height_px, pg.width_px, strip_ids)
    o = np.array(orig)
    L2 = L[np.ix_(o, o)] + rng.normal(0, noise, (len(o), len(o))).astype(np.float32)
    same = o[:, None] == o[None, :]
    fin = L[np.isfinite(L)]
    L2[same] = float(fin.min())
    np.fill_diagonal(L2, -np.inf)
    content = {p: (t.page_id.split("#")[0], t.strip_index) for p, t in pieces.items()}
    return new_ids, L2.astype(np.float32), GroundTruth(gt.version, pieces, pg_out, gt.missing), content, twin_of


def detect_twins(compat: Compat, k: int = 10, tau: float = 0.8) -> list[tuple[int, int]]:
    """Near-identical strips from the compatibility alone: two strips are twins if
    their successor distributions and their predecessor distributions (top-k,
    softmax weights) both have cosine >= tau, and they are each other's best such
    match. (An appearance embedding can be added the same way.)"""
    idx, val = compat.candidates(k)
    n = compat.n
    r, c = np.nonzero(idx >= 0)
    j = idx[r, c]
    v = val[r, c].astype(np.float64)
    w = np.exp(np.clip(v - val[r, 0], -30, 0))
    R = sparse.csr_matrix((w, (r, j)), shape=(n, n))
    colmax = np.full(n, -np.inf)
    np.maximum.at(colmax, j, v)
    wc = np.exp(np.clip(v - colmax[j], -30, 0))
    Cm = sparse.csr_matrix((wc, (j, r)), shape=(n, n))       # row = column of L

    def unit(M):
        nr = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()) + 1e-12
        return sparse.diags(1 / nr) @ M

    Sr, Sc = unit(R) @ unit(R).T, unit(Cm) @ unit(Cm).T
    S = Sr.minimum(Sc).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    best = np.full(n, -1)
    bval = np.zeros(n)
    for i in range(n):
        row = S.getrow(i)
        if row.nnz:
            t = row.indices[np.argmax(row.data)]
            best[i], bval[i] = t, row.data.max()
    return [(i, int(best[i])) for i in range(n)
            if best[i] > i and best[best[i]] == i and bval[i] >= tau]


def solve_with_twins(ids: list[str], L: np.ndarray, pairs: list[tuple[int, int]],
                     s: Settings) -> Solution:
    """Merge policy: each twin pair becomes one node (scores: the better of the
    two members), the merged pile is solved once, and every chain is written
    twice - once with the first members, once with their twins - so original
    and copy come out as two identical orders. Untwinned strips appear once."""
    n = len(ids)
    partner = np.full(n, -1)
    for a, b in pairs:
        partner[a], partner[b] = b, a
    reps = [i for i in range(n) if partner[i] < 0 or i < partner[i]]
    rep_of = {r: k for k, r in enumerate(reps)}
    members = [[r] + ([int(partner[r])] if partner[r] >= 0 else []) for r in reps]
    m = len(reps)
    Lm = np.full((m, m), -np.inf, np.float32)
    for a in range(2):
        for b in range(2):
            ia = np.array([g[a] if len(g) > a else g[0] for g in members])
            ib = np.array([g[b] if len(g) > b else g[0] for g in members])
            Lm = np.maximum(Lm, L[np.ix_(ia, ib)])
    np.fill_diagonal(Lm, -np.inf)
    sub = global_solve([str(k) for k in range(m)], Lm, False, s)
    chains = []
    for chain in sub.chains:
        g = [members[int(x)] for x in chain]
        chains.append([ids[x[0]] for x in g])
        copy = [ids[x[1]] for x in g if len(x) > 1]
        if copy:
            chains.append(copy)
    C = Compat.from_dense(L)
    pos = {p: k for k, p in enumerate(ids)}
    joins = np.array([(pos[a], pos[b]) for c in chains for a, b in zip(c, c[1:])], np.int64).reshape(-1, 2)
    conf = join_confidence(C, joins, "margin", s.break_logodds, s.k) if len(joins) else []
    return Solution(chains=chains, joins=[(ids[a], ids[b], float(p)) for (a, b), p in zip(joins, conf)],
                    provenance=provenance("margin", s))


def content_accuracy(gt: GroundTruth, sol: Solution, content: dict) -> float:
    """Neighbour accuracy where a twin's neighbour counts as correct: a join is
    right if its content keys are consecutive strips of one content page. Each
    true content pair can be credited once per copy that exists."""
    from collections import Counter

    instances = Counter()
    for pg in gt.pages.values():
        present = [x for x in pg.strip_ids if x is not None]
        for a, b in zip(present, present[1:]):
            instances[(content[a], content[b])] += 1
    got = Counter()
    for c in sol.chains:
        for a, b in zip(c, c[1:]):
            key = (content[a], content[b])
            if key in instances and got[key] < instances[key]:
                got[key] += 1
    return sum(got.values()) / max(sum(instances.values()), 1)


# --------------------------------------------------------------------------- damage: distractors


def add_distractors(ids: list[str], L: np.ndarray, gt: GroundTruth, n_junk: int,
                    bias: float = 0.0, seed: int = 0):
    """Junk pieces (unrelated paper): their scores in and out are drawn from the
    pile's own non-join scores, plus `bias` (blank junk matches everything a
    little). Each junk piece is its own one-strip page, so any join to it is false."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    fin = L[np.isfinite(L)]
    pool = np.sort(fin)[: int(len(fin) * 0.95)]          # drop the top 5%: holds the true joins
    N = n + n_junk
    L2 = np.empty((N, N), np.float32)
    L2[:n, :n] = L
    L2[n:, :] = rng.choice(pool, (n_junk, N)) + bias
    L2[:, n:] = rng.choice(pool, (N, n_junk)) + bias
    np.fill_diagonal(L2, -np.inf)
    junk = [f"junk{k:05d}" for k in range(n_junk)]
    pieces, pages = dict(gt.pieces), dict(gt.pages)
    for j in junk:
        pid = f"JUNK/{j}"
        pieces[j] = PieceTruth(j, "JUNK", pid, 0, 1, False, 0.0, 0.0, 0.0, "unknown", "unknown", 0.0)
        pages[pid] = PageTruth(pid, "JUNK", "", 100, 100, [j])
    return ids + junk, L2, GroundTruth(gt.version, pieces, pages, gt.missing), set(junk)


def distractor_report(sol: Solution, junk: set[str]) -> dict:
    """False-join rate on distractors: share of junk pieces joined to a real strip,
    and share of all joins that touch junk."""
    touched, joins_junk, joins = set(), 0, 0
    for c in sol.chains:
        for a, b in zip(c, c[1:]):
            joins += 1
            if (a in junk) != (b in junk):
                joins_junk += 1
                touched.add(a if a in junk else b)
    return {"junk_joined_rate": len(touched) / max(len(junk), 1),
            "joins_touching_junk": joins_junk / max(joins, 1)}


# --------------------------------------------------------------------------- damage: torn strips
#
# Design note: torn strips and 2D placement
# -----------------------------------------
# A torn strip arrives as 2-4 segments. Each segment has a known length along
# the strip and two ends, each either a straight cut end (the page's top or
# bottom edge) or a ragged tear. Its column (which strip) and its vertical
# position y are unknown. A reconstruction is then 2D: an order of columns
# (as before) plus, inside each column, a stack of segments with offsets.
#
# Evidence:
#   v(s, t)        tear match: s's bottom tear continues as t's top tear
#                  (same strip); tears are distinctive, so v is strong
#   h(s, t), d(s, t)  the edge model across the long cut: score that t sits
#                  right of s, and its estimate of the offset y_t - y_s over the
#                  overlap (the edge agent outputs this with each score)
#   lengths, end types   measured; a column must start at a top-edge segment,
#                  end at a bottom-edge one, and its lengths sum to the page height
#
# Objective (log-odds): sum of v over stacked pairs + sum over horizontally
# adjacent, overlapping segment pairs of h weighted by overlap and by a
# Gaussian on d - (y_t - y_s). This is a 2D assignment; we solve it by
# decomposition, each stage reusing the 1D machinery:
#   1. Columns: a minimum-cost bipartite matching of bottom tears to top tears
#      (exact; scipy linear_sum_assignment), cycles broken at the weakest tear,
#      segments chained from each top-edge segment. y then follows from lengths.
#      The tear score is helped by horizontal consensus: s sits directly above
#      t if some neighbour u beside both has good scores with each and offset
#      estimates that differ by exactly s's length.
#   2. Column compatibility: L_col(A, B) = sum over overlapping segment pairs
#      (s in A, t in B, at their placed y) of h(s, t) * overlap / height,
#      counting only pairs whose offset estimate agrees with the placement
#      (|d - dy| < 3 sigma).
#   3. Order the columns with the existing ATSP (pages, clusters, break cost).
#   4. (Next) Reassign segments whose tear match is weak by horizontal
#      consensus, and allow columns with missing segments (gaps in y), using
#      the same offset gate. With weak tear evidence, stage 1 can be replaced by
#      placing segments directly from (h, d): a column is then a set of
#      segments whose horizontal neighbours agree on their offsets.
# Metrics: tear-join accuracy, column neighbour accuracy, fragment-level
# horizontal neighbour accuracy (segment pairs that touch in the truth and are
# placed side by side with overlapping y), and offset error in mm.


def synthetic_torn(page_sizes: list[int], height: float = 297.0, p_torn: float = 0.5,
                   mu_h: float = 3.0, mu_v: float = 3.0, sigma_d: float = 2.0,
                   min_len: float = 30.0, seed: int = 0) -> dict:
    """Synthetic torn strips with recorded offsets. Each strip is torn with
    probability p_torn into 2 or 3 segments at random heights. Horizontal score
    for touching segments (adjacent strips, overlapping y): N(mu_h * sqrt(overlap
    share), 1), with offset estimate = true dy + N(0, sigma_d); otherwise N(0, 1)
    and a random offset. Tear score: N(mu_v, 1) for the true continuation, else N(0, 1)."""
    rng = np.random.default_rng(seed)
    segs = []                       # (page, strip, y0, y1)
    strip_ids = []
    for p, n in enumerate(page_sizes):
        for c in range(n):
            k = 1 if rng.random() >= p_torn else int(rng.integers(2, 4))
            while True:
                cuts = np.sort(rng.uniform(0, height, k - 1))
                bounds = np.r_[0.0, cuts, height]
                if np.all(np.diff(bounds) >= min_len):
                    break
            for a, b in zip(bounds, bounds[1:]):
                segs.append((p, c, float(a), float(b)))
    order = rng.permutation(len(segs))
    segs = [segs[i] for i in order]
    S = len(segs)
    page = np.array([x[0] for x in segs]); col = np.array([x[1] for x in segs])
    y0 = np.array([x[2] for x in segs]); y1 = np.array([x[3] for x in segs])
    ov = np.clip(np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :]), 0, None)
    touch = (page[:, None] == page[None, :]) & (col[None, :] == col[:, None] + 1) & (ov > 0)
    H = rng.normal(0, 1, (S, S))
    H[touch] = rng.normal(mu_h * np.sqrt(ov[touch] / height), 1)
    D = rng.uniform(-height, height, (S, S))
    dy = y0[None, :] - y0[:, None]
    D[touch] = dy[touch] + rng.normal(0, sigma_d, touch.sum())
    below = (page[:, None] == page[None, :]) & (col[:, None] == col[None, :]) & np.isclose(y1[:, None], y0[None, :])
    V = rng.normal(0, 1, (S, S))
    V[below] = rng.normal(mu_v, 1, below.sum())
    np.fill_diagonal(H, -np.inf); np.fill_diagonal(V, -np.inf)
    return dict(page=page, col=col, y0=y0, y1=y1, length=y1 - y0, height=height,
                top_edge=np.isclose(y0, 0), bottom_edge=np.isclose(y1, height),
                H=H, D=D, V=V, touch=touch, below=below, sigma_d=sigma_d)


def stacking_consensus(data: dict) -> np.ndarray:
    """Horizontal support for stacking s directly above t: a segment u beside
    both (left or right) whose scores with s and t are good and whose offset
    estimates differ by exactly s's length. B[s, t] = best such min(h, h)."""
    H, D, length, sd = data["H"], data["D"], data["length"], data["sigma_d"]
    S = len(length)
    Hc = np.where(np.isfinite(H), H, -10.0)
    B = np.zeros((S, S))
    tol = 3 * sd * np.sqrt(2)
    for s in range(S):
        # left neighbour u: D[u, t] - D[u, s] = y_t - y_s = length[s]
        ok = np.abs(D - D[:, s:s + 1] - length[s]) < tol            # [u, t]
        left = np.where(ok, np.minimum(Hc[:, s:s + 1], Hc), -10.0).max(axis=0)
        # right neighbour w: D[s, w] - D[t, w] = length[s]
        ok = np.abs(D[s:s + 1, :] - D - length[s]) < tol            # [t, w]
        right = np.where(ok, np.minimum(Hc[s:s + 1, :], Hc), -10.0).max(axis=1)
        B[s] = np.maximum(left, 0) + np.maximum(right, 0)
    np.fill_diagonal(B, 0)
    return B


def torn_columns(data: dict, consensus: bool = True) -> list[list[int]]:
    """Stage 1: stack segments into columns by optimal tear matching (tear score
    plus, optionally, horizontal consensus on the stacking)."""
    from scipy.optimize import linear_sum_assignment

    tops = np.nonzero(~data["top_edge"])[0]          # segments whose top is a tear
    bots = np.nonzero(~data["bottom_edge"])[0]       # segments whose bottom is a tear
    nxt = {}
    V = data["V"] + (stacking_consensus(data) if consensus else 0)
    if len(tops) and len(bots):
        cost = -V[np.ix_(bots, tops)]
        cost[~np.isfinite(cost)] = 1e6
        r, c = linear_sum_assignment(cost)
        for a, b in zip(r, c):
            nxt[int(bots[a])] = int(tops[b])
    columns, used = [], set()
    for s in np.nonzero(data["top_edge"])[0]:
        colm = [int(s)]
        while colm[-1] in nxt and nxt[colm[-1]] not in used and len(colm) < 10:
            colm.append(nxt[colm[-1]])
        used.update(colm)
        columns.append(colm)
    rest = [s for s in range(len(data["y0"])) if s not in used]
    columns += [[s] for s in rest]                   # unplaced: cycles or orphans
    return columns


def torn_column_compat(data: dict, columns: list[list[int]], use_offsets: bool = True) -> np.ndarray:
    """Stage 2: log-odds-like score that column B sits right of column A."""
    y = np.zeros(len(data["y0"]))
    for colm in columns:
        acc = 0.0
        for s in colm:
            y[s] = acc
            acc += data["length"][s]
    yend = y + data["length"]
    H, D, h = data["H"], data["D"], data["height"]
    m = len(columns)
    Lc = np.zeros((m, m))
    for a, A in enumerate(columns):
        A = np.array(A)
        for b, B in enumerate(columns):
            if a == b:
                continue
            B = np.array(B)
            ov = np.clip(np.minimum(yend[A][:, None], yend[B][None, :]) - np.maximum(y[A][:, None], y[B][None, :]), 0, None)
            w = ov / h
            if use_offsets:
                ok = np.abs(D[np.ix_(A, B)] - (y[B][None, :] - y[A][:, None])) < 3 * data["sigma_d"]
                w = w * ok
            Lc[a, b] = float((H[np.ix_(A, B)] * w).sum())
    np.fill_diagonal(Lc, -np.inf)
    return Lc, y


def solve_torn(data: dict, use_offsets: bool = True, oracle_columns: bool = False,
               settings: Settings | None = None, consensus: bool = True) -> dict:
    """Columns by tear matching, column order by ATSP, y from lengths."""
    s = settings or Settings(method="tsp", break_logodds=NEG, time_limit=10)
    if oracle_columns:
        keys = sorted({(p, c) for p, c in zip(data["page"], data["col"])})
        columns = [sorted(np.nonzero((data["page"] == p) & (data["col"] == c))[0].tolist(),
                          key=lambda k: data["y0"][k]) for p, c in keys]
    else:
        columns = torn_columns(data, consensus and use_offsets)
    Lc, y = torn_column_compat(data, columns, use_offsets)
    order = order_nodes(Compat.from_dense(Lc), s, mixed=True)
    return dict(columns=columns, order=[x for chain in order for x in chain], y=y)


def torn_eval(data: dict, res: dict) -> dict:
    """Tear-join accuracy, column neighbour accuracy (columns that are exactly one
    true strip), fragment-level horizontal neighbour accuracy, and offset error."""
    cols = res["columns"]
    col_of = {s: k for k, c in enumerate(cols) for s in c}
    tear_true = {(int(a), int(b)) for a, b in zip(*np.nonzero(data["below"]))}
    tear_got = {(a, b) for c in cols for a, b in zip(c, c[1:])}
    pos = {c: k for k, c in enumerate(res["order"])}
    ta, tb = np.nonzero(data["touch"])
    frag_ok = sum(pos.get(col_of[a], -9) + 1 == pos.get(col_of[b], -9) and
                  max(res["y"][a], res["y"][b]) < min(res["y"][a] + data["length"][a], res["y"][b] + data["length"][b])
                  for a, b in zip(ta, tb))
    key = lambda c: {(int(data["page"][s]), int(data["col"][s])) for s in c}
    exact = [next(iter(key(c))) if len(key(c)) == 1 and len(c) == int(((data["page"] == data["page"][c[0]]) & (data["col"] == data["col"][c[0]])).sum()) else None
             for c in cols]
    seq = res["order"]
    col_pairs = sum(1 for a, b in zip(seq, seq[1:]) if exact[a] and exact[b] and exact[a][0] == exact[b][0] and exact[b][1] == exact[a][1] + 1)
    n_col_pairs = sum(n - 1 for n in np.bincount(np.unique(np.stack([data["page"], data["col"]], 1), axis=0)[:, 0]))
    return dict(tear_join_acc=len(tear_got & tear_true) / max(len(tear_true), 1),
                columns_exact=float(np.mean([e is not None for e in exact])),
                column_neighbour_acc=col_pairs / max(n_col_pairs, 1),
                fragment_neighbour_acc=frag_ok / max(len(ta), 1),
                offset_mae_mm=float(np.mean(np.abs(res["y"] - data["y0"]))),   # all segments
                offset_within_5mm=float(np.mean(np.abs(res["y"] - data["y0"]) < 5)),
                n_segments=len(data["y0"]))


# --------------------------------------------------------------------------- evaluation


def single_page_eval(gt: GroundTruth, ids: list[str], compat: Compat, s: Settings,
                     orient=None) -> dict:
    """benchmark.single_page with this solver on sub-matrices of `compat`."""
    from .benchmark import single_page

    pos = {p: k for k, p in enumerate(ids)}
    t = time.time()

    def solve_page(page_ids):
        pieces = np.array([pos[p] for p in page_ids])
        nodes = np.sort(np.concatenate([2 * pieces, 2 * pieces + 1])) if compat.flips else pieces
        sub = Compat.from_dense(compat.sub(nodes), compat.flips)
        o = None if orient is None else orient[nodes]
        chain = order_nodes(sub, s, mixed=False, orient=o)[0]
        return [ids[nodes[v] // 2] if compat.flips else ids[nodes[v]] for v in chain]

    r = single_page(gt, solve_page)
    r["seconds"] = time.time() - t
    return r


def load_compat(path: Path, ids_order: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return [str(x) for x in z["ids"]], z["L"]


def main() -> None:
    from .evaluate import evaluate, format_report
    from .contract import load_manifest

    ap = argparse.ArgumentParser(description="Order strips from a compatibility matrix")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("compat", type=Path, help="npz with ids (pieces) and L (n x n or 2n x 2n)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--method", choices=["tsp", "greedy", "sinkhorn"], default="tsp")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mixed", action="store_true", help="solve the whole pile at once, cut at --break")
    mode.add_argument("--single-page", action="store_true",
                      help="all strips are one page: one chain, no ground truth needed")
    ap.add_argument("--strategy", choices=["auto", "single", "cluster"], default="auto")
    ap.add_argument("--backend", choices=["lkh", "ortools"], default="lkh")
    ap.add_argument("--break", dest="brk", type=float, default=0.0,
                    help="log-odds below which a join is cut (mixed)")
    ap.add_argument("--max-cluster", type=int, default=1000)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0, help="mcmc confidence temperature")
    ap.add_argument("--confidence", choices=["sinkhorn", "margin", "mcmc"], default="sinkhorn")
    args = ap.parse_args()

    s = Settings(method=args.method, break_logodds=args.brk, strategy=args.strategy,
                 backend=args.backend, max_cluster=args.max_cluster, time_limit=args.time_limit,
                 samples=args.samples, confidence=args.confidence,
                 temperature=args.temperature)
    ids, L = load_compat(args.compat)
    flips = len(L) == 2 * len(ids)
    manifest = load_manifest(args.dataset)
    if set(ids) != {p["id"] for p in manifest["pieces"]}:
        raise SystemExit("compat ids do not match the dataset's pieces")
    compat = Compat.from_dense(L, flips)
    gt_path = args.dataset / "ground_truth.json"
    timing: dict = {}
    t = time.time()
    if args.mixed or args.single_page:
        sol = global_solve(ids, compat, flips, s, mixed=args.mixed, timing=timing)
        timing["total"] = time.time() - t
        sol.provenance = {**provenance(s.confidence, s), **sol.provenance, "args": sys.argv[1:]}
        sol.save(args.out)
        print(f"{len(ids)} pieces -> {len(sol.chains)} chains; " +
              ", ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in timing.items()))
        if gt_path.exists():
            print(format_report(evaluate(GroundTruth.load(gt_path), sol, set(ids))))
        return
    if not gt_path.exists():
        raise SystemExit("per-page mode needs ground_truth.json (page grouping); "
                         "use --single-page for one page or --mixed for a pile")
    gt = GroundTruth.load(gt_path)
    pos = {p: k for k, p in enumerate(ids)}
    r = single_page_eval(gt, ids, compat, s)
    print(f"single-page {args.method}: {r['mean']:.4f} ± {r['sd']:.4f} over {r['n_pages']} pages, "
          f"perfect {r['perfect_pages']:.3f}, {r['seconds']:.1f}s")
    # write the per-page orders (each page solved alone) as one solution
    chains = []
    from .benchmark import page_instances
    for page_id, truth in page_instances(gt).items():
        pieces = np.array(sorted(pos[p] for p in truth))
        nodes = np.sort(np.concatenate([2 * pieces, 2 * pieces + 1])) if flips else pieces
        sub = Compat.from_dense(compat.sub(nodes), flips)
        chain = order_nodes(sub, s, mixed=False)[0]
        chains.append([int(nodes[v]) for v in chain])
    covered = {v // 2 if flips else v for c in chains for v in c}
    chains += [[2 * p if flips else p] for p in range(len(ids)) if p not in covered]
    sol = to_solution(ids, compat, chains, s)
    sol.provenance["args"] = sys.argv[1:]
    sol.save(args.out)


if __name__ == "__main__":
    main()
