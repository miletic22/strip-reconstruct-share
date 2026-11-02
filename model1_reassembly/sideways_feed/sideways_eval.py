"""Combine per-pair signals for sideways-fed pages and score them by model1_reassembly/docs/sideways_protocol.md.

    uv run python model1_reassembly/sideways_feed/sideways_eval.py fit  <dev name> <terms...> --out runs/sideways/comb_<tag>.json
    uv run python model1_reassembly/sideways_feed/sideways_eval.py eval <set name> <terms...> --comb runs/sideways/comb_<tag>.json

Sets: dev = runs/deep/sr_dev_sideways, A = runs/deep/sr_test_4mm_sideways, B = runs/deep/sr_testB_sideways.
Terms (files under runs/sideways/<set>/ or runs/compat/):
  edge     compat npz of the sideways EdgeNet (its llr; L would add a pile prior)
  rhythm   strip.deep.rhythm score npz (R, and the ink at each cut)
  text     text-continuity npz (T), when built
Combination: logistic regression over ordered pairs of one page (the single-page protocol: pages
given), label = true successor, on the dev set only. Features: each term, each term times the
log-ink at the cut, and the log-ink itself. Its output is the log-odds within the page.
Eval (inked strips only, blank = dark share < 0.002, as the paper): single-page accuracy
(LKH TSP, 5 s), perfect pages, accuracy by ink along the cut, claimed vs actual of each strip's
top candidate, share of strips accepted at > 0.999; plus all-strip accuracy with blanks kept."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression

from strip.benchmark import order_accuracy
from strip.contract import GroundTruth, load_manifest
from strip.global_solve import Compat, Settings, order_nodes
from strip.pieces import _load_one

SETS = {"dev": "runs/deep/sr_dev_sideways", "A": "runs/deep/sr_test_4mm_sideways", "B": "runs/deep/sr_testB_sideways",
        # amendment 1: edge-calibrated simulator
        "dev2": "runs/deep/sr_dev_sideways_v2", "C": "runs/deep/sr_testC_sideways_v2",
        "C_s06": "runs/deep/sr_testC_sideways_s06"}     # test C again at per-page spread 0.6
EDGE = {"ftside": {"dev": "runs/compat/sr_dev_sideways_ftside.npz", "A": "runs/compat/sr_test_4mm_sideways_ftside_cal.npz",
                   "B": "runs/compat/sr_testB_sideways_ftside.npz"},
        # sideways-only fine-tune (models/deep/edgenet_s0_sidewaysonly.pt + calibration_s0_sidewaysonly.json)
        "so": {"dev": "runs/compat/sr_dev_sideways_so.npz", "A": "runs/compat/sr_test_4mm_sideways_so.npz",
               "B": "runs/compat/sr_testB_sideways_so.npz", "dev2": "runs/compat/sr_dev_sideways_v2_so.npz",
               "C": "runs/compat/sr_testC_sideways_v2_so.npz", "C_s06": "runs/compat/sr_testC_sideways_s06_so.npz"}}
COMPAT = EDGE["so"]


class Data:
    def __init__(self, name: str, terms: list[str]):
        self.ds = Path(SETS[name])
        z = np.load(COMPAT[name])
        self.ids = [str(x) for x in z["ids"]]
        self.pos = {p: i for i, p in enumerate(self.ids)}
        self.gt = GroundTruth.load(self.ds / "ground_truth.json")
        self.cuts = json.loads((self.ds / "cuts.json").read_text())
        cache = Path("runs/sideways") / name / "blank.json"
        if cache.exists():
            self.blank = json.loads(cache.read_text())
        else:
            self.blank = {}
            for e in load_manifest(self.ds)["pieces"]:
                q = _load_one((e["id"], self.ds / e["file"]))
                self.blank[q.id] = bool((q.ink > 0.5).mean() < 0.002)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(self.blank))
        r = np.load(Path("runs/sideways") / name / "rhythm.npz")    # ink at each cut (rows 0-3 of the bands)
        self.ink_top, self.ink_bot = r["edge_ink_top"], r["edge_ink_bot"]
        self.M, self.extra = {}, {}
        for t in terms:
            if t == "edge":
                self.M[t] = np.where(np.isfinite(z["llr"]), z["llr"], -50).astype(np.float64)
                continue
            r = np.load(Path("runs/sideways") / name / f"{t}.npz")
            assert [str(x) for x in r["ids"]] == self.ids
            key = {"rhythm": "R", "text": "T"}.get(t.split("_")[0], "R")
            self.M[t] = np.nan_to_num(r[key].astype(np.float64), nan=0.0)
            if key == "T":                         # hyphen at the end of the upper line; text available
                self.extra[t] = [r["H"].astype(np.float64), r["A"].astype(np.float64)]
        self.terms = terms
        self.pages = [[s for s in pg.strip_ids if s is not None] for pg in self.gt.pages.values()]
        self.page_docs = [pg.doc_id.rsplit("_p", 1)[0] for pg in self.gt.pages.values()]
        self.page_of = {p: k for k, strips in enumerate(self.pages) for p in strips}

    def feats(self, idx: np.ndarray) -> np.ndarray:
        """(n, n, f) features for the strips idx of one page."""
        ink = np.log(np.minimum(self.ink_bot[idx][:, None], self.ink_top[idx][None, :]) + 1e-3)
        cols = [ink]
        for t in self.terms:
            m = self.M[t][np.ix_(idx, idx)]
            cols += [m, m * ink]
            if t in self.extra:
                cols += [x[np.ix_(idx, idx)] for x in self.extra[t]]
        return np.stack(cols, -1)


def pairs(d: Data):
    X, y = [], []
    for strips in d.pages:
        ins = [p for p in strips if not d.blank[p]]
        if len(ins) < 2:
            continue
        idx = np.array([d.pos[p] for p in ins])
        F = d.feats(idx)
        succ = {a: b for a, b in zip(strips, strips[1:]) if not d.blank[a] and not d.blank[b]}
        Y = np.zeros((len(ins), len(ins)), bool)
        for i, a in enumerate(ins):
            if a in succ:
                Y[i, ins.index(succ[a])] = True
        off = ~np.eye(len(ins), dtype=bool)
        X.append(F[off]); y.append(Y[off])
    return np.concatenate(X), np.concatenate(y)


def fit(args) -> None:
    d = Data(args.set, args.terms)
    X, y = pairs(d)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    lr = LogisticRegression(C=args.C, max_iter=2000).fit((X - mu) / sd, y)
    out = {"terms": args.terms, "mu": mu.tolist(), "sd": sd.tolist(), "w": lr.coef_[0].tolist(),
           "b": float(lr.intercept_[0]), "fit_set": args.set, "n_pairs": int(len(y)), "n_pos": int(y.sum())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k in ("terms", "w", "n_pairs", "n_pos")}))


def comb_matrix(d: Data, idx: np.ndarray, c: dict) -> np.ndarray:
    F = (d.feats(idx) - np.array(c["mu"])) / np.array(c["sd"])
    L = F @ np.array(c["w"]) + c["b"]
    np.fill_diagonal(L, -1e4)
    return L


def solve(L: np.ndarray, seed: int) -> list[int]:
    perm = np.random.default_rng(seed).permutation(len(L))
    sub = Compat.from_dense(L[np.ix_(perm, perm)], False)
    return [int(perm[v]) for v in order_nodes(sub, Settings(method="tsp", time_limit=5.0), mixed=False)[0]]


def evaluate(args) -> dict:
    d = Data(args.set, args.terms)
    c = json.loads(args.comb.read_text()) if args.comb else None
    acc, perfect, kinds, docs = [], [], {"0": [], "<1%": [], "<3%": [], ">=3%": []}, []
    claim_p, claim_y = [], []
    for k, strips in enumerate(d.pages):
        ins = [p for p in strips if not d.blank[p]]
        if len(ins) < 2:
            continue
        idx = np.array([d.pos[p] for p in ins])
        L = comb_matrix(d, idx, c) if c else d.M["edge"][np.ix_(idx, idx)].copy()
        np.fill_diagonal(L, -1e4)
        order = [ins[v] for v in solve(L, k)]
        touch = [(a, b) for a, b in zip(strips, strips[1:]) if not d.blank[a] and not d.blank[b]]
        if not touch:
            continue
        found = set(zip(order, order[1:]))
        hits = [t in found for t in touch]
        acc.append(np.mean(hits)); perfect.append(all(hits))
        docs.append(d.page_docs[k])
        for (a, b), h in zip(touch, hits):
            i = d.cuts[a]["bottom_ink"]
            kinds["0" if i == 0 else "<1%" if i < 0.01 else "<3%" if i < 0.03 else ">=3%"].append(h)
        # each strip's top candidate within the page, with its probability (softmax over the row:
        # within-page posterior that this is the successor, given the strip has one)
        succ = dict(touch)
        for i, a in enumerate(ins):
            if a not in succ:
                continue
            row = L[i] - L[i].max()
            p = np.exp(row) / np.exp(row).sum()
            j = int(p.argmax())
            claim_p.append(float(p[j])); claim_y.append(ins[j] == succ[a])
    claim_p, claim_y = np.array(claim_p), np.array(claim_y)
    claims = {}
    for t in (0.99, 0.999):
        m = claim_p > t
        n, s = int(m.sum()), int(claim_y[m].sum())
        lo = float(beta.ppf(0.025, s, n - s + 1)) if n else float("nan")
        claims[f">{t}"] = {"n": n, "share_of_strips": round(n / len(claim_p), 4),
                           "actual": round(s / n, 4) if n else None, "actual_ci_low": round(lo, 4) if n else None}
    # bootstrap over documents
    acc_a, docs_a = np.array(acc), np.array(docs)
    ud = np.unique(docs_a)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        pick = rng.choice(ud, len(ud))
        boots.append(np.mean(np.concatenate([acc_a[docs_a == u] for u in pick])))
    n_all = sum(len(v) for v in kinds.values())
    res = {"set": args.set, "terms": args.terms, "comb": str(args.comb) if args.comb else None,
           "pages": len(acc), "documents": len(ud),
           "inked_single_page": round(float(acc_a.mean()), 4),
           "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
           "perfect_pages": round(float(np.mean(perfect)), 4),
           "by_cut_ink": {k: {"share": round(len(v) / n_all, 3), "acc": round(float(np.mean(v)), 3)}
                          for k, v in kinds.items() if v},
           "claimed_vs_actual": claims}
    print(json.dumps(res, indent=1))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(res, indent=1))
    return res


def text_term(args) -> None:
    """Text continuity across uncertain cuts (see module doc): solve each page with the current
    combination, split the order where a join's within-page probability is below --tau,
    read every fragment (Tesseract, srp+srp_latn) and score, for every ordered pair of
    fragments, whether the last line read from one continues into the first line of the
    other (strip.lm.LineScorer PMI). Pieces lie with their text upside down, so in reading
    order a fragment that follows in strip order is read first."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from strip.lm import LineScorer, usable
    from strip.textsearch import compose, edge_shift_fn, paper_gray, read_lines
    d = Data(args.set, args.terms)
    c = json.loads(args.comb.read_text()) if args.comb else None
    z = np.load(COMPAT[args.set])
    shift = z["shift"]
    man = {e["id"]: e for e in load_manifest(d.ds)["pieces"]}
    n = len(d.ids)
    T = np.full((n, n), np.nan, np.float32)
    H = np.zeros((n, n), np.float32)
    A = np.zeros((n, n), np.float32)
    frags_all = []
    for k, strips in enumerate(d.pages):
        ins = [p for p in strips if not d.blank[p]]
        if len(ins) < 2:
            continue
        idx = np.array([d.pos[p] for p in ins])
        L = comb_matrix(d, idx, c) if c else d.M["edge"][np.ix_(idx, idx)].copy()
        np.fill_diagonal(L, -1e4)
        order = solve(L, k)
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        if args.oracle:           # diagnostic ceiling only: true order, split where the cut has < 1% ink
            order = list(range(len(ins)))
            P = np.zeros_like(P)
            for u in range(len(ins) - 1):
                P[u, u + 1] = float(d.cuts[ins[u]]["bottom_ink"] >= 0.01 and ins[u + 1] == dict(zip(strips, strips[1:])).get(ins[u]))
        frags, cur = [], [order[0]]
        for u, v in zip(order, order[1:]):
            if P[u, v] >= args.tau:
                cur.append(v)
            else:
                frags.append(cur); cur = [v]
        frags.append(cur)
        frags_all += [[int(idx[v]) for v in f] for f in frags]
    gray = {}

    def img(i):
        if i not in gray:
            p = d.ids[i]
            gray[i] = paper_gray(_load_one((p, d.ds / man[p]["file"])))
        return gray[i]

    def read(frag):
        ims = [img(i) for i in frag]
        sub = shift[np.ix_(frag, frag)]
        page = compose(ims, list(range(len(frag))), shift_fn=edge_shift_fn(sub, ims))
        reading = np.ascontiguousarray(np.rot90(page, 1))
        lines = [l.text for l in read_lines(reading) if usable(l.text)]
        return (lines[0], lines[-1]) if lines else (None, None)

    with ThreadPoolExecutor(args.workers) as ex:
        ends = list(ex.map(read, frags_all))
    print(f"{len(frags_all)} fragments, {sum(e[0] is not None for e in ends)} with text", flush=True)
    scorer = LineScorer()
    by_page: dict[int, list[int]] = {}
    for fi, f in enumerate(frags_all):
        by_page.setdefault(d.page_of[d.ids[f[0]]], []).append(fi)
    todo, where = [], []
    for fis in by_page.values():
        for fa in fis:            # fa then fb in strip order: last strip of fa meets first strip of fb
            for fb in fis:
                if fa == fb:
                    continue
                upper, lower = ends[fb][1], ends[fa][0]    # fb is read before fa
                if upper is None or lower is None:
                    continue
                todo.append((upper, lower)); where.append((frags_all[fa][-1], frags_all[fb][0], upper))
    pm = scorer.pmi(todo)
    for (i, j, upper), (tot, _) in zip(where, pm):
        T[i, j] = tot
        A[i, j] = 1
        H[i, j] = float(upper.rstrip().endswith(("-", "‐", "¬")))
    out = Path("runs/sideways") / args.set / f"{args.name}.npz"
    np.savez(out, ids=np.array(d.ids), T=T, H=H, A=A)
    print(f"text pairs {len(todo)} -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval", "text"])
    ap.add_argument("set", choices=list(SETS))
    ap.add_argument("terms", nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--comb", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--oracle", action="store_true", help="diagnostic: fragments from the true order")
    ap.add_argument("--name", default="text")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--edge", choices=list(EDGE), default="so", help="which sideways edge model's compat file")
    a = ap.parse_args()
    COMPAT.update(EDGE[a.edge])
    if a.cmd == "text":
        text_term(a)
    elif a.cmd == "fit":
        assert a.set in ("dev", "dev2"), "combinations are fitted on a dev set only"
        fit(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
