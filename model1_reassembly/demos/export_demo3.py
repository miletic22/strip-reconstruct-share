"""Data for demo3 (scroll story: pages shredded, bagged, poured out, scanned and
reassembled). Everything shown as "reassembled" is the solver's real output on the
Serbian 4 mm test set (frozen edge model, TSP per page); seams carry the real
ground-truth check.

Per page: a sprite of its strips in true order (straightened for display, as in
the paper's appendix), each strip's box in the sprite, vertical offsets for the
true and the solved order, the solved order, and which seams are correct; plus a
full-resolution close-up of the reassembled page.

usage: uv run --with matplotlib --with scipy python model1_reassembly/demos/export_demo3.py [demo3/data]"""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import paper_reconstruct as pr  # noqa: E402
from strip import shredder as sh  # noqa: E402

DS, SET = Path("runs/deep/sr_test_4mm"), "sr_test_4mm"
FP_SHOW, FP_SIG = 180, 40          # fingerprint bins: display (~5 sprite px; a text line is 13-17 px) / grouping
PAGES = [  # (page, label)
    ("parl_973d4744_p14/p0", "Zakon, Narodna skupština"),
    ("cac_1525367e_p1/p0", "Poziv za podnošenje ponude, Grad Čačak"),
    ("eko_8e2f6465_p1/p0", "Program za industrijsku bezbednost, Vlada Republike Srbije"),
]
SCALE = 0.25


def offsets(strips):
    off = np.concatenate([[0], np.cumsum([pr.vertical_offset(a, b) for a, b in zip(strips, strips[1:])])])
    return (off - off.min()).astype(int)


def damage_strips(full: list[np.ndarray], seed: int = 3) -> tuple[list[np.ndarray], list[dict]]:
    """Simulated damage on the law page's own strips, with the simulator's functions
    (strip.shredder): a crumpled strip, a coffee stain and an official stamp across
    neighbouring strips. Returns the damaged strips (true order) and, per magnifier
    stop, the strip index and the height (0..1) to look at."""
    rng = np.random.default_rng(seed)
    px_mm = 300 / 25.4
    H = max(s.shape[0] for s in full)
    xs = np.cumsum([0] + [s.shape[1] for s in full])
    page = np.full((H, xs[-1], 3), 255, np.float32)
    for x, s in zip(xs, full):
        page[:s.shape[0], x:x + s.shape[1]] = s
    stain = np.clip(sh.make_stain(rng, px_mm) * 2.6, 0, 0.75)          # a strong coffee ring, to be seen
    sy = int(H * 0.36)
    sh.overlay(page, stain, (150, 105, 55), int(xs[19] - stain.shape[1] * 0.4), sy - stain.shape[0] // 2)
    stamp = sh.make_stamp(rng, px_mm, top="OGLEDNI PEČAT • SIMULACIJA", mid="PRIMER", shield=False)   # fictional
    ty = int(H * 0.72)
    sh.overlay(page, stamp, sh.INKS["violet"], int(xs[27] - stamp.shape[1] / 2), ty - stamp.shape[0] // 2)
    out = [np.clip(page[:s.shape[0], x:x + s.shape[1]], 0, 255) for x, s in zip(xs, full)]
    k = 9                                                                  # one crumpled strip
    rgb, _ = sh.wrinkle(out[k].astype(np.float32), np.ones(out[k].shape[:2], np.float32), 2.2, rng)
    out[k] = np.clip(rgb, 0, 255)
    stops = [{"kind": "wrinkle", "i": k, "y": 0.45},
             {"kind": "stain", "i": 19, "y": sy / H},
             {"kind": "stamp", "i": 27, "y": ty / H}]
    return [o.astype(np.uint8) for o in out], stops


def sprite_of(strips: list[np.ndarray], scale: float) -> np.ndarray:
    small = [cv2.resize(s, (max(1, round(s.shape[1] * scale)), round(s.shape[0] * scale)), interpolation=cv2.INTER_AREA)
             for s in strips]
    H = max(s.shape[0] for s in small)
    out = np.full((H, sum(s.shape[1] for s in small), 3), 255, np.uint8)
    x = 0
    for s in small:
        out[:s.shape[0], x:x + s.shape[1]] = s
        x += s.shape[1]
    return out


def seam_closeup(out: Path, gt: dict, story_pids: list[str], page: int = 0, h: int = 260, n_wrong: int = 3) -> dict:
    """The microscope in the `match` scene: one real strip of page `page` (with its left
    neighbour for context), and at its right edge the true right neighbour and the
    n_wrong best-scoring wrong candidates among the story's strips. Scores are the raw
    EdgeNet edge similarity S_edge from runs/compat (what the solver ranks by). Vertical
    placement of each candidate is display only (pr.vertical_offset, as for the pages)."""
    z = np.load(f"runs/compat/{SET}.npz")
    ids = [str(x) for x in z["ids"]]
    ix = {p: i for i, p in enumerate(ids)}
    S = z["S_edge"].astype(float)
    truth = [p for p in gt["pages"][story_pids[page]]["strip_ids"] if p]
    pool = [p for pid in story_pids for p in gt["pages"][pid]["strip_ids"] if p]
    gray = lambda p: np.repeat(cv2.cvtColor(pr.rectify(pr.scan(DS, p, False)), cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
    ink = lambda col: (255 - col.mean(axis=(1, 2))) > 90              # rows where ink touches the edge
    # the strip: most ink meeting ink across its true right seam, in some h-row window
    best = None
    for k in range(1, len(truth) - 1):
        a, b = gray(truth[k]), gray(truth[k + 1])
        d = pr.vertical_offset(a, b)
        ea = ink(a[:, -3:]).astype(float)
        eb = np.zeros_like(ea); src = ink(b[:, :3])
        lo, hi = max(0, d), min(len(ea), len(src) + d); eb[lo:hi] = src[lo - d:hi - d]
        sc = np.convolve(ea * eb, np.ones(h), "valid")
        if best is None or sc.max() > best[0]:
            best = (sc.max(), k, int(sc.argmax()))
    _, k, y0 = best
    A, prev = truth[k], truth[k - 1]
    a, l = gray(A), gray(prev)
    def window(img, dy):                                              # img rows [y0-dy, y0-dy+h), white-padded
        o = np.full((h, img.shape[1], 3), 255, np.uint8)
        lo, hi = max(0, y0 - dy), min(img.shape[0], y0 - dy + h)
        if hi > lo: o[lo - (y0 - dy):hi - (y0 - dy)] = img[lo:hi]
        return o
    left = np.hstack([window(l, -pr.vertical_offset(l, a)), window(a, 0)])
    row = S[ix[A]]
    others = sorted((p for p in pool if p != A), key=lambda p: -row[ix[p]])
    wrong = [p for p in others if p != truth[k + 1]][:n_wrong]
    cands, tiles, x = [], [left], left.shape[1]
    for p in list(reversed(wrong)) + [truth[k + 1]]:                 # ascending score, the true one last
        c = gray(p)
        cands.append({"x": x, "w": c.shape[1], "score": round(float(row[ix[p]])), "rank": others.index(p) + 1,
                      "ok": p == truth[k + 1], "page": story_pids.index(gt["pieces"][p]["page_id"])})
        tiles.append(window(c, pr.vertical_offset(a, c))); x += c.shape[1]
    e = np.diff(np.concatenate([[0], ink(a[y0:y0 + h, -3:]).astype(int), [0]]))   # where letters are cut by A's right edge
    a_runs = [[int(s0), int(s1)] for s0, s1 in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if s1 - s0 >= 4]
    cv2.imwrite(str(out / "seam.png"), np.hstack(tiles)[..., 0])     # grayscale PNG: crisp edges when magnified
    scores = np.array([row[ix[p]] for p in others])
    return {"img": "data/seam.png", "h": h, "k": k, "left_w": left.shape[1], "a_x": l.shape[1], "cands": cands,
            "n_pool": len(others), "rank_true": others.index(truth[k + 1]) + 1,
            "median": round(float(np.median(scores))), "a_runs": a_runs}


def resample(x, n):
    return cv2.resize(np.asarray(x, np.float32).reshape(-1, 1), (1, n), interpolation=cv2.INTER_AREA).ravel()


def match_data(profiles, page_of, ids):
    """The two signals of the 'sort' scene, both from real data.
    (a) fingerprint: each strip's ink profile along its length (where its text lines are),
        grouped without labels (average linkage on line-rhythm signatures, as page_signatures.py);
        clusters are named after the page most of their strips come from, clusters < 5 strips -> -1.
    (b) magnet: each strip's most likely right-hand neighbour among all strips of the three pages,
        with the edge model's calibrated probability sigmoid(L)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    show = [resample(p, FP_SHOW) for p in profiles]
    top = max(float(np.percentile(np.concatenate(show), 99)), 1e-6)
    fp = ["".join("0123456789abcdef"[min(15, int(v / top * 15 + .5))] for v in s) for s in show]

    def sig(p):
        x = resample(p, FP_SIG)
        x = x - np.convolve(x, np.ones(4) / 4, "same")         # keep the line rhythm only
        return x / (np.linalg.norm(x) + 1e-9)
    S = np.stack([sig(p) for p in profiles]); C = S @ S.T
    D = np.clip(1 - C, 0, 2); np.fill_diagonal(D, 0)
    cl = fcluster(linkage(squareform(D, checks=False), "average"), 4, "maxclust")
    page_of = np.asarray(page_of); grp = np.full(len(cl), -1)
    for c in set(cl):
        m = cl == c
        if m.sum() >= 5:
            grp[m] = np.bincount(page_of[m]).argmax()
    probe = int(np.argmax([C[i, grp == 0].mean() if grp[i] == 0 else -9 for i in range(len(S))]))
    zids, L, _ = pr.compat(SET)
    index = {p: i for i, p in enumerate(zids)}
    sub = L[np.ix_([index[p] for p in ids], [index[p] for p in ids])].astype(np.float64)
    nx = sub.argmax(axis=1)
    pn = 1 / (1 + np.exp(-sub[np.arange(len(ids)), nx]))
    print(f"fingerprints: {int((grp == page_of).sum())}/{len(ids)} strips in their page's pile; "
          f"no pile {np.flatnonzero(grp < 0).tolist()}, wrong pile {np.flatnonzero((grp >= 0) & (grp != page_of)).tolist()}")
    Cn = C.copy(); np.fill_diagonal(Cn, -9)
    nn = np.argsort(-Cn, axis=1)[:, :4]                         # each strip's most similar fingerprints, any page
    nn_ok = float(np.mean(page_of[nn] == page_of[:, None]))
    print(f"fingerprint neighbours on the same page: {100 * nn_ok:.1f}%")
    return {"fp": fp, "grp": grp.tolist(), "probe": probe, "psim": np.round(C[probe], 2).tolist(),
            "nx": nx.tolist(), "pn": np.round(pn, 3).tolist(),
            "nn": nn.tolist(), "nw": np.round(np.take_along_axis(C, nn, 1), 2).tolist()}


def pile_data(out: Path, cols: int = 20, tw: int = 60) -> dict | None:
    """The 10,648-strip pile for the scale scene: a thumbnail atlas of its 193 pages (from
    their PDFs) and, per page, one letter per strip in true order: b blank (set aside),
    g its join to the right neighbour was found, r missed, e last strip. Read from
    runs/scale/sr_pile10k_detail.json (model1_reassembly/large_piles/run_pile.py) and sr_pile10k.json."""
    det, summ = Path("runs/scale/sr_pile10k_detail.json"), Path("runs/scale/sr_pile10k.json")
    if not det.exists():
        return None
    pages = json.loads(det.read_text())["pages"]
    th = round(tw * 297 / 210)
    rows = (len(pages) + cols - 1) // cols
    atlas = np.full((rows * th, cols * tw, 3), 255, np.uint8)
    codes = []
    for n, pg in enumerate(pages):
        stem = pg["page"].split("/")[0]
        with pymupdf.open(Path("data/sr_pile10k_pdfs") / f"{stem}.pdf") as doc:
            pix = doc[0].get_pixmap(dpi=40, alpha=False)
            im = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        r, c = divmod(n, cols)
        atlas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = im
        st = pg["strips"]                                       # joins only between strips with text
        codes.append("".join("b" if b else ("e" if f is None or st[k + 1][0] else ("g" if f else "r"))
                             for k, (b, f) in enumerate(st)))
    cv2.imwrite(str(out / "pile_atlas.jpg"), cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    r = json.loads(summ.read_text())
    stats = {k: r[k] for k in ("true_joins_recovered_inked", "true_joins_recovered", "join_precision", "review_999",
                               "review_99", "blank_strips", "top1_inked", "shortlist_recall_inked")}
    t = r["timing"]
    stats["minutes"] = round((t["load_seconds"] + t["embed_seconds"] + t["shortlist_seconds"] + t["exact_seconds"]
                              + t["features"] + t["solve"]) / 60)
    stats["strips"] = sum(len(c) for c in codes)
    stats["docs"] = len({pg["page"].split("_p")[0] for pg in pages})
    docs = [pg["page"].split("_p")[0] for pg in pages]          # which document each page belongs to
    return {"atlas": "data/pile_atlas.jpg", "cols": cols, "tw": tw, "th": th, "pages": codes, "docs": docs, "stats": stats}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo3/data")
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((DS / "ground_truth.json").read_text())
    pages = []
    profiles, page_of, all_ids = [], [], []
    for n, (pid, label) in enumerate(PAGES):
        truth = [p for p in gt["pages"][pid]["strip_ids"] if p]
        shown, ok, margins, acc = pr.solve_page(DS, SET, pid)
        full = {p: pr.rectify(pr.scan(DS, p, False)) for p in truth}
        rank = {p: k for k, p in enumerate(truth)}
        small = [cv2.resize(full[p], (max(1, round(full[p].shape[1] * SCALE)), round(full[p].shape[0] * SCALE)),
                            interpolation=cv2.INTER_AREA) for p in truth]
        profiles += [(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) < 140).mean(axis=1) for x in small]
        page_of += [n] * len(truth); all_ids += truth
        H = max(s.shape[0] for s in small)
        boxes, x = [], 0
        sprite = np.full((H, sum(s.shape[1] for s in small), 3), 255, np.uint8)
        for s in small:
            sprite[:s.shape[0], x:x + s.shape[1]] = s
            boxes.append([x, s.shape[1], s.shape[0]])
            x += s.shape[1]
        cv2.imwrite(str(out / f"page{n}.jpg"), cv2.cvtColor(sprite, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        strips_full = [full[p] for p in truth]
        cv2.imwrite(str(out / f"hiclean{n}.jpg"), cv2.cvtColor(sprite_of(strips_full, 2 * SCALE), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 86])
        if n == 0:
            strips_full, damage = damage_strips(strips_full)
            cv2.imwrite(str(out / "page0_damaged.jpg"), cv2.cvtColor(sprite_of(strips_full, SCALE), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(out / f"hi{n}.jpg"), cv2.cvtColor(sprite_of(strips_full, 2 * SCALE), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 86])
        hw = [max(1, round(x.shape[1] * 2 * SCALE)) for x in strips_full]
        hi_boxes = [[int(x), int(w), round(f.shape[0] * 2 * SCALE)] for x, w, f in zip(np.cumsum([0] + hw[:-1]), hw, strips_full)]
        solved = [rank[p] for p, _ in shown]
        dy_true = (offsets([full[p] for p in truth]) * SCALE).round().astype(int).tolist()
        dy_solved = (offsets([full[p] for p, _ in shown]) * SCALE).round().astype(int).tolist()
        # the intact page, from its PDF: the text block cropped to the inked strips' span
        # (blank margin strips are not in this set) and sized like the sprite
        with pymupdf.open(Path("data/sr_gov_pdfs/test") / f"{pid.split('/')[0]}.pdf") as doc:
            pix = doc[0].get_pixmap(dpi=150, alpha=False)
            page = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        cols = np.where((page.mean(axis=2) < 200).sum(axis=0) > 0)[0]
        # the blank margin strips are not in the test set (published protocol), so the inked
        # strips span the text block only; keep the margins' share to draw true A4 pages
        margin = [cols[0] / page.shape[1], (page.shape[1] - 1 - cols[-1]) / page.shape[1]]
        hiW = sprite_of([full[p] for p in truth], 2 * SCALE).shape
        intact = cv2.resize(page, (round(hiW[1] / (1 - sum(margin))), hiW[0]), interpolation=cv2.INTER_AREA)  # whole A4 page
        cv2.imwrite(str(out / f"intact{n}.jpg"), cv2.cvtColor(intact, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        pages.append({"id": pid, "label": label, "sprite": f"data/page{n}.jpg", "intact": f"data/intact{n}.jpg", "hi": f"data/hi{n}.jpg", "hiclean": f"data/hiclean{n}.jpg", "hi_strips": hi_boxes, "page_margin": margin,
                      "height": H, "strips": boxes, "dy_true": dy_true, "solved": solved, "dy_solved": dy_solved,
                      "seam_ok": [bool(o) for o in ok], "margin": [round(float(x), 2) for x in margins],
                      "accuracy": acc})
        print(pid, len(truth), "strips", f"{100 * acc:.1f}%")
    seam = seam_closeup(out, gt, [p for p, _ in PAGES])
    match = match_data(profiles, page_of, all_ids)
    pile = pile_data(out)
    (out / "story.json").write_text(json.dumps({"pages": pages, "damage": damage, "seam": seam, "match": match,
                                                "pile": pile, "set": SET}, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
