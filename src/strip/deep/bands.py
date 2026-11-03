"""Edge bands: the rows of ink just inside a piece's top and bottom edges.

A band follows the extracted edge column by column (pieces.Piece.edge_band), so
the cut itself is "unrolled" to a straight line and the band is R x W (W = strip
length, ~3400 px at 300 dpi). Bands are stored as uint8 ink (0 = paper or
backing, 255 = full ink), nearest row first.

Synthetic training data is cached one shredded page per .npz:
    top, bot   (n, R, Wmax) uint8, zero padded on the right
    width      (n,) strip lengths
    k          (n,) strip index left to right on the page (gaps where a strip was
               a sliver or blank and dropped, as in the published protocol)
    ink        (n,) ink fraction
and an index.json listing each file's source document (for document-level
train / calibration splits).

    python -m strip.deep.bands <pdf_dir> [...] --out runs/deep/cache/<name>
        --real-copies 4 --relayouts 6 --workers 8
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from dataclasses import replace

import numpy as np

from ..pieces import BACKING_TOL, CALIBRATED_BACKING, Piece, extract

ROWS = 24
BLANK_INK = 0.0015       # strips with less ink than this are dropped, like blank strips in D1-D3


BACKING = CALIBRATED_BACKING   # generate.BACKING_RGB, painted behind every piece


def backing(p: Piece) -> np.ndarray:
    """The backing ink_map separates from paper: the calibrated one when the piece's
    measured backing is within scanner noise of it (so EdgeNet sees exactly its training
    input), else the measured one."""
    bg = np.asarray(p.background, np.float64)
    return BACKING if np.linalg.norm(bg - BACKING) <= BACKING_TOL else bg


def ink_map(p: Piece) -> np.ndarray:
    """Darkness of every pixel that is not explained as paper, backing or a blend of
    the two (the blurred cut edge). Unlike Piece.ink it keeps coloured ink: blue
    stamps, signatures and hyperlinks are common on Serbian official paper, and
    Piece.ink drops anything with colour so that the blue backing never counts.
    Ink of the backing's own colour at the cut edge is taken for backing: the scan
    cannot tell them apart."""
    rgb = p.rgb.astype(np.float32)
    paper = np.asarray(p.tint, np.float32)
    d = backing(p) - paper
    c = rgb - paper
    alpha = (c @ d) / float(d @ d)
    resid = np.linalg.norm(c - alpha[..., None] * d, axis=2)
    blend = np.clip((35 - resid) / 20, 0, 1) * np.clip((1.15 - alpha) / 0.1, 0, 1)
    level = float(paper.mean())
    dark = np.clip((level - 25 - rgb.mean(axis=2)) / max(level - 60, 1), 0, 1)
    ink = dark * (1 - blend)
    h = ink.shape[0]
    rows = np.arange(h)[:, None]
    inside = (rows >= np.floor(p.top)[None]) & (rows < np.ceil(p.bottom)[None])
    return np.where(inside, ink, 0).astype(np.float32)


def piece_bands(p: Piece, rows: int = ROWS, colour: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if colour:
        p = replace(p, ink=ink_map(p))
    top = p.edge_band("top", rows, skip=0)
    bot = p.edge_band("bottom", rows, skip=0)
    return (np.clip(top * 255, 0, 255).astype(np.uint8), np.clip(bot * 255, 0, 255).astype(np.uint8))


def stack_bands(bands: list[tuple[np.ndarray, np.ndarray]], wmax: int | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(top, bot, width), zero padded on the right to the longest band (or to wmax)."""
    wmax = max(t.shape[1] for t, _ in bands) if wmax is None else wmax
    n, r = len(bands), bands[0][0].shape[0]
    top = np.zeros((n, r, wmax), np.uint8)
    bot = np.zeros((n, r, wmax), np.uint8)
    width = np.zeros(n, np.int32)
    for i, (t, b) in enumerate(bands):
        top[i, :, :t.shape[1]] = t
        bot[i, :, :b.shape[1]] = b
        width[i] = t.shape[1]
    return top, bot, width


def _task(args) -> dict | None:
    kind, src, pno, seed, script, paras_from = args[:6]
    wide = args[6] if len(args) > 6 else None
    sideways = args[7] if len(args) > 7 else 0.0
    from . import pages, shred
    from .. import shredder as S
    rng = np.random.default_rng(seed)
    try:
        if kind == "pdf":
            gray = pages.render_page(Path(src), pno)
        else:
            paras = []
            for f in paras_from:
                paras += pages.paragraphs(Path(f))
            if sum(len(x) for x in paras) < 300:
                return None
            gray = pages.layout_page(paras, rng, script)
        turned = bool(rng.random() < sideways)
        if turned:                                  # fed sideways: the cuts run along the text lines
            gray = np.ascontiguousarray(np.rot90(gray, 1 if rng.random() < 0.5 else 3))
        info = None
        if wide is None:
            strips = [(k, rgb, ink, None) for k, rgb, ink in shred.shred_page(gray, rng)]
        else:
            base = None if wide.get("base") is None else S.Params(**wide["base"])
            strips, info = shred.shred_page_wide(gray, rng, tuple(wide["spreads"]), wide["damage_share"],
                                                 base=base, profile_r=wide.get("profile_r"))
        bands, ks, inks = [], [], []
        for k, rgb, ink, geom in strips:
            if ink < BLANK_INK:
                continue
            p = extract(rgb.astype(np.float32))
            t, b = piece_bands(p)
            if geom:
                t, b = shred.apply_geom(t, geom), shred.apply_geom(b, geom)
            bands.append((t, b))
            ks.append(k)
            inks.append(ink)
        if len(bands) < 3:
            return None
        top, bot, width = stack_bands(bands)
        res = {"top": top, "bot": bot, "width": width, "k": np.array(ks, np.int32),
               "ink": np.array(inks, np.float32)}
        if info is not None:
            res["_info"] = info
        res["_sideways"] = turned
        return res
    except Exception as e:  # a bad PDF page must not stop a long build
        print(f"skip {kind} {src} {pno}: {type(e).__name__}: {e}", flush=True)
        return None


def build(pdf_dirs: list[Path], out: Path, real_copies: int, relayouts: int, workers: int,
          seed: int = 0, limit: int | None = None, wide: dict | None = None, sideways: float = 0.0) -> None:
    from . import pages
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pdfs = sorted(f for d in pdf_dirs for f in Path(d).glob("*.pdf"))
    plist = pages.list_pages(pdf_dirs)
    tasks = []
    for pdf, pno in plist:
        for _ in range(real_copies):
            tasks.append(("pdf", str(pdf), pno, int(rng.integers(1 << 31)), None, None))
    # re-layouts draw paragraphs from one source document (several page files of
    # the same document share the prefix before the last "_p")
    docs: dict[str, list[str]] = {}
    for f in pdfs:
        docs.setdefault(doc_key(f), []).append(str(f))
    for key, files in sorted(docs.items()):
        for r in range(relayouts * len(files)):
            tasks.append(("relayout", key, 0, int(rng.integers(1 << 31)),
                          "cyr" if r % 2 == 0 else "lat", files))
    rng.shuffle(tasks)
    if limit:
        tasks = tasks[:limit]
    if wide is not None or sideways:
        tasks = [t + (wide, sideways) for t in tasks]
    index, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_task, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs)):
            t = futs[fut]
            res = fut.result()
            if res is None:
                continue
            name = f"{len(index):05d}.npz"
            info = res.pop("_info", None)
            turned = res.pop("_sideways")
            np.savez(out / name, **res)
            src = t[1]
            index.append({"file": name, "kind": t[0], "doc": doc_key(Path(src)) if t[0] == "pdf" else src,
                          "src": src, "page": t[2], "script": t[4], "n": int(len(res["k"]))})
            if info is not None:
                index[-1]["wide"] = info
            if turned:
                index[-1]["sideways"] = True
            if len(index) % 50 == 0:
                print(f"{len(index)}/{len(tasks)} pages, {time.time() - t0:.0f}s", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=0))
    print(f"done: {len(index)} shredded pages in {time.time() - t0:.0f}s", flush=True)


def doc_key(f: Path) -> str:
    """Source document of a page file: 'cac_1e537168_p1.pdf' -> 'cac_1e537168'."""
    s = Path(f).stem
    return s.rsplit("_p", 1)[0] if "_p" in s else s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--real-copies", type=int, default=4)
    ap.add_argument("--relayouts", type=int, default=6, help="re-laid-out pages per source page")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--spreads", type=float, nargs="*",
                    help="v2 caches: per page, draw every shredder knob within x/÷(1 + s), s from this list "
                         "(on top of shred.random_params); enables the wide mode (shred.shred_page_wide)")
    ap.add_argument("--damage-share", type=float, default=0.0,
                    help="wide mode: share of pages with realistic damage (shred.DAMAGE_TRAIN)")
    ap.add_argument("--sideways", type=float, default=0.0,
                    help="share of pages turned 90 degrees before shredding (fed sideways)")
    ap.add_argument("--base-params", type=Path,
                    help="wide mode: shredder settings (a generator_params.json) to draw profiles around")
    ap.add_argument("--profile-range", type=float,
                    help="with --base-params: each page gets its own shredder profile, every SPREAD_KEYS knob "
                         "within x/÷ this factor of the base (shredder.draw_profile), instead of random_params")
    a = ap.parse_args()
    wide = None if a.spreads is None else {"spreads": a.spreads, "damage_share": a.damage_share}
    if wide is not None and a.base_params is not None:
        from dataclasses import fields
        from .. import shredder as S
        g = json.loads(a.base_params.read_text())
        wide["base"] = {k: v for k, v in g.items() if k in {f.name for f in fields(S.Params)}}
        wide["profile_r"] = a.profile_range or S.PROFILE_R
    build(a.pdf_dirs, a.out, a.real_copies, a.relayouts, a.workers, a.seed, a.limit, wide, a.sideways)


if __name__ == "__main__":
    main()
