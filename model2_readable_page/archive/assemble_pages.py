"""Pages from a mixed pile: Stage 1's cautious chains -> whole pages for Stage 2.

`global_solve --mixed` cuts its tour wherever a join is uncertain; on the simulated
4 mm dev pile (40 pages, 2,278 strips) that leaves 1,254 chains, 1,106 of them single
strips, but every multi-strip chain is pure. This groups them into pages and orders
each page, using only the strips and Stage 1's compat file:

  1. units: Stage 1's chains (kept together); inked or blank by their own pixels
  2. page signal: text lines run across every strip of a page at the same heights,
     so the ink profile along a strip (from its page-top end, blurred 3 bins of
     4 px, shift <= 1 bin) matches its page-mates. On the dev pile a strip's best
     match is on its own page 94% of the time. Units of clearly different length
     (> 3%) cannot share a page.
  3. grouping: average-linkage clustering of the inked units within each length
     class, into as many pages as the class's strips fill (page width / strip width,
     A4 or US Letter by length, else the median length's own width)
  4. blank units (no evidence) go to the pages of their length class that are
     furthest below their expected strip count
  5. order: Stage 1's own open-path TSP (global_solve.tsp_paths, LKH) on the compat
     log-odds among each page's strips

Writes a contract-style solution.json (chains = pages, flipped = []).

usage (from repo root):
  uv run --with rapidfuzz python model2_readable_page/archive/assemble_pages.py --set runs/stage2/kill_dev \
      --compat runs/stage2/kill_dev_compat.npz --mixed runs/stage2/kill_dev_solution.json \
      --out runs/stage2/kill_dev_pages.json
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from kill_test import crop_gray  # noqa: E402
from strip.global_solve import tsp_paths  # noqa: E402
from strip.pieces import extract  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BIN = 4
INKED = 0.002          # share of dark pixels above which a strip carries text (cf. model1_reassembly/large_piles/run_pile.py)


def strip_info(job):
    ds, pid = job
    p = extract(cv2.imread(str(Path(ds) / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
    g = crop_gray(p)
    pr = (255.0 - g.astype(np.float32)).sum(0)[::-1]                       # from the page-top end
    n = len(pr) // BIN
    return pid, pr[:n * BIN].reshape(n, BIN).sum(1), float((g < 128).mean()), g.shape[1], g.shape[0]


def ncc(Q: np.ndarray, shift: int = 1) -> np.ndarray:
    Q = cv2.GaussianBlur(Q, (0, 0), sigmaX=3, sigmaY=0.01)                 # along each profile only
    A = Q - Q.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-6
    best = None
    for s in range(-shift, shift + 1):
        C = A @ np.roll(A, s, 1).T
        best = C if best is None else np.maximum(best, C)
    return best


def page_width_strips(length_px: float, strip_px: float, dpi: int) -> float:
    mm = length_px / dpi * 25.4
    for long_, short in ((297, 210), (279.4, 215.9)):
        if abs(mm / long_ - 1) < 0.05:
            return short / (strip_px / dpi * 25.4)
        if abs(mm / short - 1) < 0.05:
            return long_ / (strip_px / dpi * 25.4)
    return 210 / (strip_px / dpi * 25.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="runs/stage2/kill_dev")
    ap.add_argument("--compat", default="runs/stage2/kill_dev_compat.npz")
    ap.add_argument("--mixed", default="runs/stage2/kill_dev_solution.json")
    ap.add_argument("--out", default="runs/stage2/kill_dev_pages.json")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--join_weight", type=float, default=0.0, help="add w * p(join) from the compat file")
    ap.add_argument("--link", default="spectral", help="spectral, or a scipy linkage (average, complete)")
    ap.add_argument("--pitch_factor", type=float, default=1.08,
                    help="cut pitch / trimmed strip width (paper lost at the cuts; ~8% on the 4 mm simulation)")
    ap.add_argument("--merge_max", type=float, default=0.75, help="largest mean distance at which a fragment rejoins")
    ap.add_argument("--tau", type=float, default=0.15, help="spectral affinity exp(-distance / tau)")
    ap.add_argument("--len_tol", type=float, default=0.10,
                    help="units whose lengths differ by more than this cannot share a page (torn ends make ~5%)")
    a = ap.parse_args()
    ds = ROOT / a.set
    sol = json.loads((ROOT / a.mixed).read_text())
    z = np.load(ROOT / a.compat)
    ids = [str(x) for x in z["ids"]]
    idx = {p: i for i, p in enumerate(ids)}
    with ProcessPoolExecutor(12) as ex:
        info = {r[0]: r[1:] for r in ex.map(strip_info, [(str(ds), p) for p in ids])}
    chains = sol["chains"]
    lens = np.array([np.median([info[p][2] for p in c]) for c in chains])
    inked = np.array([any(info[p][1] > INKED for p in c) for c in chains])
    strip_px = float(np.median([info[p][3] for p in ids])) * a.pitch_factor  # trimmed width + paper lost at the cuts
    N = max(len(v[0]) for v in info.values())

    def unit_profile(c):
        P = np.zeros(N, np.float32)
        for p in c:
            P[:len(info[p][0])] += info[p][0]
        return P / len(c)

    # length classes: cluster the unit lengths with a 3% tolerance
    order = np.argsort(lens)
    cls = np.zeros(len(chains), int)
    for k in range(1, len(order)):
        cls[order[k]] = cls[order[k - 1]] + (lens[order[k]] > lens[order[k - 1]] * (1 + a.len_tol))
    pages: list[list[int]] = []                                          # lists of chain indices
    for c in np.unique(cls):
        members = np.nonzero(cls == c)[0]
        ink_m = [m for m in members if inked[m]]
        n_strips = sum(len(chains[m]) for m in members)
        k = max(1, int(round(n_strips / page_width_strips(np.median(lens[members]), strip_px, a.dpi))))
        if len(ink_m) <= 1:
            groups = [list(members)]
        else:
            C = ncc(np.stack([unit_profile(chains[m]) for m in ink_m]))
            if a.join_weight:                                            # Stage 1's own join evidence
                first = np.array([idx[chains[m][0]] for m in ink_m]); last = np.array([idx[chains[m][-1]] for m in ink_m])
                Lj = z["L"][np.ix_(last, first)]
                J = 1 / (1 + np.exp(-np.maximum(Lj, Lj.T)))               # p(one unit directly follows the other)
                C = C + a.join_weight * J
            D = np.clip(1 - C, 0, 3); np.fill_diagonal(D, 0)
            if a.link == "spectral":                                     # favours page-sized groups
                from sklearn.cluster import SpectralClustering
                Aff = np.exp(-((D + D.T) / 2) / a.tau)
                lab = SpectralClustering(n_clusters=min(k, len(ink_m)), affinity="precomputed", random_state=0,
                                         assign_labels="cluster_qr").fit_predict(Aff)
            else:
                lab = fcluster(linkage(squareform((D + D.T) / 2, checks=False), a.link), t=min(k, len(ink_m)),
                               criterion="maxclust")
            groups = [[m for m, l in zip(ink_m, lab) if l == g] for g in np.unique(lab)]
            # a page holds at most one page's worth of inked strips: split any group that is
            # too big (average linkage chains similar pages together) into page-sized parts
            per_page = sum(len(chains[m]) for m in ink_m) / k
            pos = {m: i for i, m in enumerate(ink_m)}
            done = False
            while not done:
                done = True
                for gi, g in enumerate(groups):
                    size = sum(len(chains[m]) for m in g)
                    parts = int(round(size / per_page))
                    if parts >= 2 and len(g) >= parts:
                        sub = np.array([pos[m] for m in g])
                        Ds = (D[np.ix_(sub, sub)] + D[np.ix_(sub, sub)].T) / 2
                        lab2 = fcluster(linkage(squareform(Ds, checks=False), "average"), t=parts, criterion="maxclust")
                        if len(np.unique(lab2)) > 1:
                            groups[gi:gi + 1] = [[m for m, l in zip(g, lab2) if l == h] for h in np.unique(lab2)]
                            done = False
                            break
            # then fold fragments back: a group under half a page joins the group it is most
            # similar to (mean distance), if the two still fit on one page
            def size(g):
                return sum(len(chains[m]) for m in g)
            merged = True
            while merged:
                merged = False
                for g in sorted(groups, key=size):
                    if size(g) >= 0.5 * per_page:
                        break
                    gi = [pos[m] for m in g]
                    best, arg = np.inf, None
                    for h in groups:
                        if h is g or size(h) + size(g) > 1.15 * per_page:
                            continue
                        d = float(D[np.ix_(gi, [pos[m] for m in h])].mean())
                        if d < best:
                            best, arg = d, h
                    if arg is not None and best < a.merge_max:
                        arg.extend(g); groups.remove(g); merged = True
                        break
            target = n_strips / len(groups)
            for m in sorted((m for m in members if not inked[m]), key=lambda m: -len(chains[m])):
                g = min(groups, key=lambda G: sum(len(chains[x]) for x in G) - target)
                g.append(m)
        pages += groups
    out_chains = []
    for g in pages:
        strips = [p for m in g for p in chains[m]]
        sub = z["L"][np.ix_([idx[p] for p in strips], [idx[p] for p in strips])]
        path = tsp_paths(sub, False, None)
        out_chains.append([strips[i] for seg in path for i in seg])
    (ROOT / a.out).write_text(json.dumps({"chains": out_chains, "flipped": [], "joins": []}))
    print(f"{len(chains)} chains ({inked.sum()} inked) -> {len(out_chains)} pages -> {a.out}")

    gt_path = ds / "ground_truth.json"                                    # scoring only, when truth exists
    if gt_path.exists():
        gt = json.loads(gt_path.read_text())
        pg = {p: v["page_id"] for p, v in gt["pieces"].items()}
        nxt = {x: y for v in gt["pages"].values() for x, y in zip(v["strip_ids"], v["strip_ids"][1:])}
        purity = [max(np.bincount(np.unique([pg[p] for p in c], return_inverse=True)[1])) / len(c) for c in out_chains]
        inked_pg = [[p for p in c if info[p][1] > INKED] for c in out_chains]
        ipur = [max(np.bincount(np.unique([pg[p] for p in c], return_inverse=True)[1])) / len(c) for c in inked_pg if c]
        joins = [(x, y) for c in out_chains for x, y in zip(c, c[1:])]
        ij = [(x, y) for x, y in joins if info[x][1] > INKED and info[y][1] > INKED]
        print(f"page purity (all strips) median {np.median(purity):.3f} mean {np.mean(purity):.3f}; "
              f"inked strips median {np.median(ipur):.3f} mean {np.mean(ipur):.3f}; "
              f"pages >= 0.95 inked purity {np.mean(np.array(ipur) >= 0.95):.2f}")
        print(f"joins right: all {np.mean([nxt.get(x) == y for x, y in joins]):.3f}, "
              f"between inked strips {np.mean([nxt.get(x) == y for x, y in ij]):.3f} (n={len(ij)})")


if __name__ == "__main__":
    main()
