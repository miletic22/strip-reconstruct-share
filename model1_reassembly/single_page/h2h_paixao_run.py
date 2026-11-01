"""Run Paixao et al. CVPR 2020 (deeprec-cvpr20) on our benchmark pages.

Runs in the separate venv runs/h2h/venv (TensorFlow 2.15, tf.compat.v1), never in the
project's .venv, and does not import the `strip` package:

    runs/h2h/venv/bin/python -I model1_reassembly/single_page/h2h_paixao_run.py adapt <contract_dir> <docrec_dir>
    runs/h2h/venv/bin/python -I model1_reassembly/single_page/h2h_paixao_run.py run <docrec_root> <contract_dir> <out.npz>
        [--vshift 3] [--repo runs/h2h/ext/deeprec-cvpr20]

`adapt` converts a contract set (pieces rotated 90 deg clockwise, painted/padded with the
blue backing) back to the docrec layout <docrec_dir>/D###/{strips/D#####.png,masks/*.npy}
(rotated back, mask = not-backing, filled, largest component) and writes index.json
mapping each docrec doc to our page id and its piece ids in true order.

`run` mirrors deeprec-cvpr20/run.py (experiment1.sh, proposed, vshift 3): the released
model cdip_0.2_1000_32x64_128_fire3_1.0_0.1, input 3000x64, feat 128 at fire3, sigmoid,
Sauvola binarisation, Strips(filter_blanks=True), random.seed(0) + per-doc shuffle. The
solver is SolverConcorde's exact ATSP with the same integerisation (dummy node, Jonker-
Volgenant transform, max_precision=2), solved to optimality with HiGHS (scipy.milp, DFJ
subtour cuts) because Concorde/QSopt do not build on macOS arm64. Accuracy is
docrec.metrics.accuracy. Saved per page: the dissimilarity matrix in true strip order
(D[i, j] = cost of strip j right of strip i), their solution mapped to our piece ids, and
their accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MIN_H = 3000                                        # Proposed input height (run.py --input-size 3000 64)
BACKING_BGR = np.array((150, 72, 38), np.float32)   # strip.generate.BACKING_RGB reversed


# ----------------------------------------------------------------------------- adapter

def _largest_filled(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n > 2:
        mask = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = np.pad(mask.astype(np.uint8), 1)
    ff = m.copy()
    cv2.floodFill(ff, None, (0, 0), 1)
    return (m.astype(bool) | (ff == 0))[1:-1, 1:-1]


def adapt(contract: Path, out: Path, erode: int = 0) -> None:
    gt = json.loads((contract / "ground_truth.json").read_text())
    files = {p["id"]: p["file"] for p in json.loads((contract / "manifest.json").read_text())["pieces"]}
    out.mkdir(parents=True, exist_ok=True)
    index, padded, bridged = {}, 0, 0
    for k, (page_id, page) in enumerate(sorted(gt["pages"].items()), 1):
        ids = [s for s in page["strip_ids"] if s is not None]
        if len(ids) < 2:
            continue
        if len(ids) > 99 or k > 999:
            raise ValueError("docrec naming allows 3-digit docs and 2-digit strips")
        doc = f"D{k:03d}"
        (out / doc / "strips").mkdir(parents=True, exist_ok=True)
        (out / doc / "masks").mkdir(parents=True, exist_ok=True)
        for r, pid in enumerate(ids, 1):
            img = cv2.imread(str(contract / files[pid]), cv2.IMREAD_COLOR)
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)        # back to a vertical strip
            mask = np.linalg.norm(img.astype(np.float32) - BACKING_BGR, axis=2) > 45
            mask = _largest_filled(mask)
            if erode:   # drop the JPEG-blended paper/backing fringe
                mask = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)) > 0
            ys, xs = np.nonzero(mask)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            img, mask = img[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1]
            empty = np.nonzero(~mask.any(1))[0]
            if len(empty):         # their border offsets need paper on every row: bridge gaps
                full = np.nonzero(mask.any(1))[0]   # with the nearest row's extent, blank paper
                for y in empty:
                    mask[y] = mask[full[np.argmin(np.abs(full - y))]]
                    img[y] = 255
                bridged += 1
            img[~mask] = 0
            if len(img) < MIN_H:   # their network input is 3000 rows: pad short strips with blank paper
                t = (MIN_H - len(img)) // 2
                b = MIN_H - len(img) - t
                img = cv2.copyMakeBorder(img, t, b, 0, 0, cv2.BORDER_REPLICATE)
                img[:t] = 255; img[len(img) - b:] = 255
                mask = np.pad(mask, ((t, b), (0, 0)), mode="edge")
                padded += 1
            cv2.imwrite(str(out / doc / "strips" / f"{doc}{r:02d}.png"), img)
            np.save(out / doc / "masks" / f"{doc}{r:02d}.npy", (mask * 255).astype(np.uint8))
        index[doc] = {"page_id": page_id, "piece_ids": ids}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"adapted {len(index)} pages -> {out} ({padded} strips padded to {MIN_H} rows, {bridged} with empty rows bridged)")


# ----------------------------------------------------------------------------- exact ATSP

def concorde_int_arcs(C: np.ndarray, max_precision: int = 2) -> np.ndarray:
    """Integer ATSP arc costs exactly as SolverConcorde builds them for Concorde
    (dummy node, ATSP->TSP transform, inf replacement, shift, x10 scaling, int32)."""
    inst = np.pad(np.array(C, np.float64), ((0, 1), (0, 1)), mode="constant", constant_values=0)
    n = len(inst)
    T = np.full((2 * n, 2 * n), np.inf)
    np.fill_diagonal(T, 0.0)
    T[n:, :n] = inst
    T[:n, n:] = inst.T
    np.fill_diagonal(T[n:, :n], -np.inf)
    np.fill_diagonal(T[:n, n:], -np.inf)
    fin = np.isfinite(T)
    lo, hi = T[fin].min(), T[fin].max()
    T[T == np.inf] = hi + 2 * (hi - lo)
    T[T == -np.inf] = lo - 2 * (hi - lo)
    if T.min() < 0:
        T -= T.min()
    if T.max() < 1:
        T += 1 - T.max()
    for _ in range(max_precision):
        if np.all(np.modf(T)[0] == 0) or (T * 10).max() >= 2 ** 31 - 1:
            break
        T = T * 10
    T = T.astype(np.int32).astype(np.int64)
    A = T[n:, :n].copy()            # arc i -> j of the ATSP
    np.fill_diagonal(A, 0)
    return A


def exact_atsp_tour(A: np.ndarray) -> list[int]:
    """Optimal Hamiltonian cycle of the integer ATSP A (HiGHS MILP, lazy DFJ cuts)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    n = len(A)
    arcs = [(i, j) for i in range(n) for j in range(n) if i != j]
    col = {a: k for k, a in enumerate(arcs)}
    c = np.array([A[i, j] for i, j in arcs], float)
    rows = []
    for i in range(n):
        rows.append(([col[(i, j)] for j in range(n) if j != i], 1, 1))
        rows.append(([col[(j, i)] for j in range(n) if j != i], 1, 1))
    while True:
        M = lil_matrix((len(rows), len(arcs)))
        lb, ub = [], []
        for r, (idx, l, u) in enumerate(rows):
            M[r, idx] = 1
            lb.append(l); ub.append(u)
        res = milp(c, constraints=LinearConstraint(M.tocsr(), lb, ub), integrality=np.ones(len(arcs)),
                   bounds=Bounds(0, 1), options={"time_limit": 600})
        if res.x is None:
            raise RuntimeError(res.message)
        succ = {i: j for (i, j), v in zip(arcs, res.x) if v > 0.5}
        seen, cycles = set(), []
        for s in range(n):
            if s in seen:
                continue
            cyc, v = [], s
            while v not in seen:
                seen.add(v); cyc.append(v); v = succ[v]
            cycles.append(cyc)
        if len(cycles) == 1:
            return cycles[0]
        for cyc in cycles:
            S = set(cyc)
            rows.append(([col[(i, j)] for i in S for j in S if i != j], 0, len(S) - 1))


def solve_like_concorde(C: np.ndarray) -> list[int]:
    """Open path as SolverConcorde.solve returns it (dummy node removed)."""
    A = concorde_int_arcs(C)
    tour = exact_atsp_tour(A)
    d = len(A) - 1
    k = tour.index(d)
    return tour[k + 1:] + tour[:k]


def exact_stsp_tour(W: np.ndarray) -> list[int]:
    """Optimal tour of the symmetric TSP W (HiGHS MILP, lazy subtour cuts), from node 0
    (Concorde's .sol tours start at node 0)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    n = len(W)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    c = np.array([W[i, j] for i, j in edges], float)
    rows = [([k for k, e in enumerate(edges) if v in e], 2, 2) for v in range(n)]
    while True:
        M = lil_matrix((len(rows), len(edges)))
        for r, (idx, _, _) in enumerate(rows):
            M[r, idx] = 1
        res = milp(c, constraints=LinearConstraint(M.tocsr(), [r[1] for r in rows], [r[2] for r in rows]),
                   integrality=np.ones(len(edges)), bounds=Bounds(0, 1), options={"time_limit": 600})
        if res.x is None:
            raise RuntimeError(res.message)
        adj = {v: [] for v in range(n)}
        for (i, j), v in zip(edges, res.x):
            if v > 0.5:
                adj[i].append(j); adj[j].append(i)
        seen, comps = set(), []
        for s0 in range(n):
            if s0 in seen:
                continue
            comp, prev, v = [], None, s0
            while v not in seen:
                seen.add(v); comp.append(v)
                nxt = adj[v][0] if adj[v][0] != prev else adj[v][1]
                prev, v = v, nxt
            comps.append(comp)
        if len(comps) == 1:
            return comps[0]
        for comp in comps:
            S = set(comp)
            rows.append(([k for k, (i, j) in enumerate(edges) if (i in S) != (j in S)], 2, np.inf))


def resolve(npz: Path, out: Path, repo: Path) -> None:
    """Their SolverConcorde wrapper, unmodified, on the saved dissimilarities; only the
    Concorde binary call (_run_concorde: same numeric transform, then the exact symmetric
    TSP optimum instead of `concorde`) is replaced. Shows what their wrapper returns."""
    sys.path.insert(0, str(repo.resolve()))
    import docrec.solverconcorde as sc
    from docrec.metrics import accuracy

    def _run(self, matrix, fname):
        if matrix.min() < 0: matrix -= matrix.min()
        if matrix.max() < 1: matrix += 1 - matrix.max()
        for _ in range(self.max_precision):
            if np.all(np.modf(matrix)[0] == 0) or (matrix * 10).max() >= (2 ** 31 - 1):
                break
            matrix = matrix * 10
        return exact_stsp_tour(matrix.astype(np.int32).astype(np.int64))

    sc.ConcordeATSPSolver._run_concorde = _run
    z = np.load(npz)
    rng = random.Random(0)
    res = {"pages": {}}
    for k, page in enumerate(z["pages"]):
        D = z[f"D{k}"].astype(np.float64)
        ids = [str(x) for x in z[f"ids{k}"]]
        perm = list(range(len(D)))
        rng.shuffle(perm)                                 # shuffled position -> true rank
        C = D[np.ix_(perm, perm)]
        sol = sc.SolverConcorde(maximize=False, max_precision=2).solve(C).solution
        acc = accuracy(sol, perm)
        res["pages"][str(page)] = {"accuracy": acc, "order": [ids[perm[i]] for i in sol]}
    a = np.array([p["accuracy"] for p in res["pages"].values()])
    res["mean"], res["sd"] = float(a.mean()), float(a.std())
    out.write_text(json.dumps(res, indent=1))
    print(f"{npz.name}: their wrapper + exact TSP: mean {100 * a.mean():.2f} over {len(a)} pages", flush=True)


# ----------------------------------------------------------------------------- run

def run(root: Path, contract: Path, out: Path, vshift: int, repo: Path, limit: int = 0) -> None:
    repo = repo.resolve()
    sys.path.insert(0, str(repo))
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    from docrec.compatibility.proposed import Proposed
    from docrec.metrics import accuracy
    from docrec.strips import Strips

    random.seed(0)
    tf.set_random_seed(0)
    model_id = "cdip_0.2_1000_32x64_128_fire3_1.0_0.1"
    info = json.loads((repo / "traindata" / model_id / "info.json").read_text())
    sess = tf.Session(config=tf.ConfigProto(device_count={"GPU": 0}))
    algo = Proposed(str(repo / info["best_model_left"]), str(repo / info["best_model_right"]), vshift,
                    (3000, 64), feat_dim=128, feat_layer="fire3", activation="sigmoid",
                    sample_height=info["sample_height"], thresh_method="sauvola", sess=sess)

    gt = json.loads((contract / "ground_truth.json").read_text())
    idx_file = root / "index.json"
    if idx_file.exists():                  # adapted contract set
        index = json.loads(idx_file.read_text())
    else:                                  # raw UFES release: D### <-> our "D###/p0"
        index = {}
        for page_id, page in gt["pages"].items():
            ids = [s for s in page["strip_ids"] if s is not None]
            if len(ids) >= 2:
                index[page_id.split("/")[0]] = {"page_id": page_id, "piece_ids": ids}
    docs = sorted(index)[:limit] if limit else sorted(index)
    res, mats = {"vshift": vshift, "model_id": model_id, "root": str(root), "pages": {}}, {}
    t_all = time.time()
    for it, doc in enumerate(docs, 1):
        t0 = time.time()
        # adapted contract sets already define the strip set (blank strips were dropped when
        # the set was made), so both methods see the same strips; raw UFES pages use their filter
        strips = Strips(path=str(root / doc), filter_blanks=not idx_file.exists())
        for r, st in enumerate(sorted(strips.strips, key=lambda x: x.index)):
            st.index = r                     # 0-based, as their filter_blanks path leaves it
        strips.shuffle()
        init_perm = strips.permutation()
        algo.run(strips)
        C = algo.compatibilities.astype(np.float64)
        sol = solve_like_concorde(C)
        acc = accuracy(sol, init_perm)
        ids = index[doc]["piece_ids"]
        if len(init_perm) != len(ids):
            raise ValueError(f"{doc}: docrec kept {len(init_perm)} strips, page has {len(ids)}")
        inv = np.argsort(init_perm)                 # true rank -> shuffled position
        D = C[inv][:, inv]                          # true order
        order = [ids[init_perm[k]] for k in sol]
        res["pages"][index[doc]["page_id"]] = {"doc": doc, "accuracy": acc, "order": order,
                                               "n": len(ids), "seconds": time.time() - t0}
        mats[index[doc]["page_id"]] = D
        print(f"[{it}/{len(docs)}] {doc} n={len(ids)} acc={100 * acc:.2f}% ({time.time() - t0:.1f}s)", flush=True)
    a = np.array([p["accuracy"] for p in res["pages"].values()])
    res["mean"], res["sd"], res["seconds"] = float(a.mean()), float(a.std()), time.time() - t_all
    print(f"mean {100 * a.mean():.2f} sd {100 * a.std():.2f} over {len(a)} pages", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    pages = sorted(mats)
    np.savez_compressed(out, pages=np.array(pages),
                        **{f"D{k}": mats[p] for k, p in enumerate(pages)},
                        **{f"ids{k}": np.array(index[res["pages"][p]["doc"]]["piece_ids"])
                           for k, p in enumerate(pages)})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("adapt"); a.add_argument("contract", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--erode", type=int, default=0, help="erode the paper mask by this many pixels")
    r = sub.add_parser("run"); r.add_argument("root", type=Path); r.add_argument("contract", type=Path)
    r.add_argument("out", type=Path); r.add_argument("--vshift", type=int, default=3)
    r.add_argument("--limit", type=int, default=0, help="first N docs only (smoke test)")
    r.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2] / "runs/h2h/ext/deeprec-cvpr20")
    v = sub.add_parser("resolve"); v.add_argument("npz", type=Path); v.add_argument("out", type=Path)
    v.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2] / "runs/h2h/ext/deeprec-cvpr20")
    args = ap.parse_args()
    if args.cmd == "resolve":
        resolve(args.npz, args.out, args.repo)
    elif args.cmd == "adapt":
        adapt(args.contract, args.out, args.erode)
    else:
        run(args.root, args.contract, args.out, args.vshift, args.repo, args.limit)


if __name__ == "__main__":
    main()
