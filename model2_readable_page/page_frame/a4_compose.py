"""Page image on a known page frame (A4), for reading by eye (model2_readable_page/docs/readable_pdf_investigation.md §2).

textsearch.compose butts the strips (cropped to their median cut edges) together and
places each by one lengthwise shift per join. On the simulated 4 mm Serbian pages
that leaves the page about 9% too narrow (paper lost at every cut) and 2-3% too
long (strip stretch adds up), with small steps inside words where a stretched strip
drifts. Here, with only the strips and Stage 1's shifts (nothing from the clean page):
  1. frame: the A4 size (portrait or landscape) nearest to the strips' length and
     count x pitch, else the strips' own extent;
  2. across: strip k sits at k * pitch (pitch = frame width / n); paper lost at the
     cuts stays a thin grey gap, so letters keep their true proportions;
  3. along: start from the EdgeNet shifts, then fit each strip's stretch s and
     shift e so its ink profile along the strip (text lines) matches its
     neighbours' (scales within 1.5%, shifts within 12 px, a few sweeps);
  4. optional --lift: lighten the frayed line along each cut (kill_test._lift_edges).
Only original pixels are moved (affine, per strip) or lightened; nothing is drawn.

usage (from repo root):
  uv run --with rapidfuzz python model2_readable_page/page_frame/a4_compose.py --pages sgas_4562f569_p1/p0,...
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
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from cut_cost import ROOT  # noqa: E402
from kill_test import crop_gray  # noqa: E402
from strip.pieces import extract, rotated  # noqa: E402
from strip.textsearch import compose, edge_shift_fn, paper_gray  # noqa: E402

GAP = 236                                   # no paper here (lost at a cut)


def a4_frame(n: int, length: float, dpi: int, strip_mm: float) -> tuple[int, int]:
    """(across, along) in px: the standard size (A4 or US Letter, either way up) nearest
    to the strips' count x pitch and length, if within 5% on both; else their own extent."""
    mm = dpi / 25.4
    across, along = n * strip_mm * mm, length
    best, size = 0.05, (int(round(across)), int(round(along)))
    for w, h in ((210, 297), (297, 210), (215.9, 279.4), (279.4, 215.9)):
        err = max(abs(across / (w * mm) - 1), abs(along / (h * mm) - 1))
        if err < best:
            best, size = err, (int(round(w * mm)), int(round(h * mm)))
    return size


def profile(im: np.ndarray) -> np.ndarray:
    p = (255.0 - im.astype(np.float32)).sum(0)
    return cv2.GaussianBlur(p[None], (0, 0), 1.5)[0]


def placed_profile(p: np.ndarray, e: float, s: float, L: int) -> np.ndarray:
    """Profile in page coordinates z = 0..L-1 (page top at L); NaN off the strip.
    Strip column u sits at z = e - (len - u) * s."""
    z = np.arange(L, dtype=np.float32)
    u = len(p) - (e - z) / s
    out = np.interp(u, np.arange(len(p)), p, left=np.nan, right=np.nan)
    return out


def refine(profiles, e, s, L, sweeps=4, reach=12, hood=3):
    e, s = np.array(e, float), np.array(s, float)
    scales = np.linspace(0.985, 1.015, 13)
    n = len(profiles)
    for _ in range(sweeps):
        placed = [placed_profile(p, e[k], s[k], L) for k, p in enumerate(profiles)]
        for k in range(n):
            nb = [placed[j] for j in range(max(0, k - hood), min(n, k + hood + 1)) if j != k]
            R = np.nanmean(np.vstack(nb), 0) if nb else None
            if R is None or np.nansum(profiles[k]) < 1e3:
                continue
            best, arg = -np.inf, (e[k], s[k])
            for sc in scales:
                for d in range(-reach, reach + 1):
                    P = placed_profile(profiles[k], e[k] + d, sc, L)
                    ok = ~np.isnan(P) & ~np.isnan(R)
                    if ok.sum() < 200:
                        continue
                    a, b = P[ok] - P[ok].mean(), R[ok] - R[ok].mean()
                    c = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
                    c -= 0.002 * abs(d) + 2.0 * abs(sc - 1)        # mild pull toward the start
                    if c > best:
                        best, arg = c, (e[k] + d, sc)
            e[k], s[k] = arg
            placed[k] = placed_profile(profiles[k], e[k], s[k], L)
        e -= np.median(e) - L                                      # most strips reach the page top
    return e, s


def render(strips, e, s, across, L, pitch, with_cover=False, slots=None, interp=cv2.INTER_LINEAR, fill=GAP):
    """slots: page slot of each strip (default 0..n-1); a missing strip leaves its slot grey."""
    canvas = np.full((across, L), fill, np.uint8)
    cover = np.zeros((across, L), np.uint8)
    for k, im in enumerate(strips):
        h, n = im.shape
        slot = int(round((k if slots is None else slots[k]) * pitch + (pitch - h) / 2))
        M = np.float32([[s[k], 0, e[k] - n * s[k]], [0, 1, slot]])
        w = cv2.warpAffine(im, M, (L, across), flags=interp, borderValue=0)
        m = cv2.warpAffine(np.full_like(im, 255), M, (L, across), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        canvas[m] = w[m]; cover[m] = 255
    page = np.ascontiguousarray(np.rot90(canvas, 1))
    return (page, np.ascontiguousarray(np.rot90(cover, 1))) if with_cover else page


def build(ds: Path, gt: dict, z, page_id: str, dpi: int, strip_mm: float | None, lift: int,
          turned: set | frozenset = frozenset(), edgenet=None):
    """strip_mm None: estimated from the strips (median paper width; real sets). Missing
    strips (None in strip_ids) keep their slot, so the page keeps its width."""
    all_ids = gt["pages"][page_id]["strip_ids"]
    slots = [k for k, pid in enumerate(all_ids) if pid]
    sids = [all_ids[k] for k in slots]
    pieces = [extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid) for pid in sids]
    pieces = [rotated(p) if pid in turned else p for p, pid in zip(pieces, sids)]   # Stage 1's turned strips
    ink = [paper_gray(p) for p in pieces]
    lum = [crop_gray(p, lift) for p in pieces]
    if edgenet is not None:                     # no dense compat file (large piles): EdgeNet on this group only
        from strip.deep.compat import compute
        shift = compute(pieces, edgenet, tta=False)["shift"]
    else:
        idx = {pid: i for i, pid in enumerate(z["ids"])}
        gi = [idx[s] for s in sids]
        shift = z["shift"][np.ix_(gi, gi)]
    fn = edge_shift_fn(shift, ink)
    order = list(range(len(sids)))
    ends = [0]
    for k in order[:-1]:                       # across a missing strip the edge shift means nothing: top-align
        ends.append(ends[-1] + (int(fn(k, k + 1)) if slots[k + 1] == slots[k] + 1 else lum[k + 1].shape[1] - lum[k].shape[1]))
    lens = np.array([im.shape[1] for im in lum])
    if strip_mm is None:
        strip_mm = float(np.median([im.shape[0] for im in lum])) / dpi * 25.4
    across, L = a4_frame(len(all_ids), float(np.percentile(lens, 90)), dpi, strip_mm)
    e0 = np.array(ends, float) - np.median(ends) + L
    profiles = [profile(im) for im in lum]
    e, s = refine(profiles, e0, np.ones(len(lum)), L)
    pitch = across / len(all_ids)
    fit, cover = render(lum, e, s, across, L, pitch, with_cover=True, slots=slots)
    return {"edge_only": render(lum, e0, np.ones(len(lum)), across, L, pitch, slots=slots),
            "a4_fit": fit, "a4_cover": cover,
            "compose": compose(lum, order, shift_fn=fn),
            "frame": (across, L), "scales": s.tolist(), "strip_mm": strip_mm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="runs/stage2/kill_dev")
    ap.add_argument("--compat", default="runs/stage2/kill_dev_compat.npz")
    ap.add_argument("--pages", default="sgas_4562f569_p1/p0,parl_4586f347_p1/p0,pi_cce5cf64_p5/p0,po_3e2461a6_p13/p0")
    ap.add_argument("--lift", type=int, default=3)
    ap.add_argument("--all", action="store_true", help="every page of the set")
    ap.add_argument("--solution", default="", help="Stage 1 solution.json: use its chains (order) instead of the "
                    "true order; each chain is named after the page most of its strips come from")
    ap.add_argument("--strip_mm", type=float, default=0, help="0: the set's generator value, else estimated")
    ap.add_argument("--out", default="model2_readable_page/out_a4")
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    gp = ds / "generator_params.json"                         # simulated sets; real sets have none
    params = json.loads(gp.read_text()) if gp.exists() else {}
    dpi = params.get("dpi") or json.loads((ds / "manifest.json").read_text())["scenario"]["dpi"]
    strip_mm = a.strip_mm or params.get("strip_mm")             # None: estimated per page
    z = np.load(ROOT / a.compat)
    if a.solution:                                              # back to back: Stage 1's order, nothing else
        sol = json.loads((ROOT / a.solution).read_text())
        assert not sol.get("flipped"), "turned pieces: rotate them before composing (not needed so far)"
        named = {}
        for chain in sol["chains"]:
            if len(chain) < 10:
                continue
            votes = Counter(gt["pieces"][c]["page_id"] for c in chain)
            name = votes.most_common(1)[0][0]
            named[name + ("" if name not in named else f"#{len(named)}")] = {"strip_ids": chain}
        gt = {"pages": named, "pieces": gt["pieces"]}
        if not a.all:
            gt["pages"] = {k: v for k, v in named.items() if k.split("#")[0] in a.pages.split(",")}
    pages = sorted(gt["pages"]) if (a.all or a.solution) else a.pages.split(",")
    for pid in pages:
        r = build(ds, gt, z, pid, dpi, strip_mm, a.lift)
        safe = pid.replace("/", "_")
        for k in ("edge_only", "a4_fit", "a4_cover", "compose"):
            cv2.imwrite(str(out / f"{safe}_{k}.png"), r[k])
        s = np.array(r["scales"])
        print(pid, "frame", r["frame"], "compose", r["compose"].shape[::-1],
              f"strip {r['strip_mm']:.2f} mm, stretch fitted: median {np.median(s):.4f}, "
              f"range {s.min():.4f}-{s.max():.4f}", flush=True)


if __name__ == "__main__":
    main()
