"""How realistic are the simulated strips? Compare strip.shredder output with real
strip-shredded paper (S-CDIP, D3: Leadership 7348 shredder, 300 dpi scans) on edge
statistics, then train real-versus-simulated classifiers that only see the edge band.

    uv run python model1_reassembly/single_page/calibrate_shredder.py --tag tuned [--set fray_loss_px=1.2 ...] [--cnn]

D3 is only the reference: simulated strips are cut from our own PDFs
(data/sr_gov_pdfs/train by default), never from benchmark images. The simulator runs
at D3's median strip width and with a black scan backing, because D3's strips were
scanned on black and then masked and painted blue by datasets/_ufes.py; everything
else uses the simulator's defaults plus any --set overrides.

Edge features (per 256-px window along each long edge, the paper side always "inward"):
  roughness   log power of the detrended edge line in octave period bands
  width       strip width (mm) and its variation along the window
  darkness    grey level and blue/red ratio at 0..8 px inside the edge, over paper only
              (column-wise median, so ink does not count), relative to the paper white
  ink         ink share at 0..3 px from the edge relative to 8..20 px (ink loss at the cut)
  scan        paper noise (high-pass sd), paper colour, bow and tilt of the strip
The GBM gets these features; the CNN gets edge-band patches (32 x 128 px, normalised
by the paper white, mostly ink-free). Both are cross-validated with documents held
out (GroupKFold), and the score is the ROC AUC: 0.5 = indistinguishable.

Results go to runs/calibrate_shredder.json (one entry per --tag).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from strip import shredder  # noqa: E402
from strip.contract import GroundTruth  # noqa: E402
from strip.datasets.physical_scans import piece_mask  # noqa: E402

PX_MM = 300 / 25.4
WIN = 256
BANDS = [(2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]
# the hand-set values the simulator started from, before calibration (for the before/after report)
INITIAL = dict(width_jitter=0.025, wander_px=0.8, fray_shared_px=1.2, fray_shared_len=60.0, fray_loss_px=1.6,
               fray_loss_len=140.0, fray_mid_px=0.7, fray_mid_len=8.0, fray_var=0.0, fray_hf_px=0.55,
               notch_rate=2.0, notch_depth_px=4.0, notch_width_px=30.0, whisker_px=1.0, ink_band_px=2.0,
               ink_loss=0.35, crush_dark=0.06, edge_yellow=0.0, edge_var=0.0, bow_px=5.0, wave_px=1.2,
               curl_shade=0.05, edge_shadow=0.1, white_gain=1.0, light_gain_sd=0.025, light_offset_sd=4.0,
               light_grad=0.03, colour_shift_sd=0.012, chroma_shift_px=0.0, blur_min=0.45, blur_max=1.0,
               noise_sigma=2.5, scan_jpeg_min=85, seg_thresh_min=0.35, seg_thresh_max=0.65, paper_tint=1.0)
FRAY_WIDTH_LOSS = 1.055   # blade pitch / measured width at the calibrated fray (7.95 mm pitch -> 7.54 mm strips)
NAIVE = dict(width_jitter=0.0, feed_skew_deg=0.0, wander_px=0.0, fray_shared_px=0.0, fray_loss_px=0.0,
             fray_mid_px=0.0, fray_hf_px=0.0, notch_rate=0.0, whisker_px=0.0, ink_loss=0.0, smear_px=0.0,
             crush_dark=0.0, bow_px=0.0, wave_px=0.0, curl_shade=0.0, stretch_sd=0.0, end_ragged_px=0.0,
             end_crop_prob=0.0, skew_deg=0.0, edge_shadow=0.0, light_gain_sd=0.0, light_offset_sd=0.0,
             light_grad=0.0, colour_shift_sd=0.0, chroma_shift_px=0.0, blur_min=0.0, blur_max=0.01, noise_sigma=0.0)


# ----------------------------------------------------------------------------- data

def simulate(pdf_dir: Path, out: Path, overrides: dict, n_pages: int, strip_mm: float, seed: int) -> None:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    random.Random(seed).shuffle(pdfs)
    p = shredder.Params(strip_mm=strip_mm, scan_backing="black", max_pages_per_doc=1, seed=seed)
    for k, v in overrides.items():
        cur = getattr(p, k)
        if isinstance(cur, bool):
            v = str(v).lower() in ("1", "true", "yes")
        elif cur is not None:
            v = type(cur)(v) if not isinstance(cur, int) or isinstance(v, int) else int(float(v))
        setattr(p, k, v)
    if out.exists():
        shutil.rmtree(out)
    shredder.shred(pdfs[:n_pages], out, p, workers=6)


def load(dataset: Path, n: int, seed: int) -> list[tuple[str, str, np.ndarray]]:
    gt = GroundTruth.load(dataset / "ground_truth.json")
    ids = sorted(gt.pieces)
    random.Random(seed).shuffle(ids)
    out = []
    for pid in ids[:n]:
        t = gt.pieces[pid]
        if t.top_edge == "page_edge" or t.bottom_edge == "page_edge":
            continue                                 # one side is the paper edge, not a cut
        im = cv2.imread(str(dataset / "pieces" / f"{pid}.jpg"))
        if t.flipped:
            im = cv2.rotate(im, cv2.ROTATE_180)
        out.append((pid, t.doc_id, im))
    return out


# ----------------------------------------------------------------------------- features

def edges(mask: np.ndarray):
    cols = np.nonzero(mask.sum(axis=0) > 5)[0]
    n = len(cols)
    cols = cols[int(0.04 * n):int(0.96 * n)]           # ends are ragged on purpose
    m = mask[:, cols]
    top = np.argmax(m, axis=0)
    bot = m.shape[0] - 1 - np.argmax(m[::-1], axis=0)
    return cols, top, bot


def band_power(e: np.ndarray) -> np.ndarray:
    x = np.arange(len(e))
    e = e - np.polyval(np.polyfit(x, e, 1), x)
    f = np.fft.rfft(e * np.hanning(len(e)))
    pw = np.abs(f) ** 2
    freq = np.fft.rfftfreq(len(e))
    out = []
    for lo, hi in BANDS:
        sel = (freq > 1 / hi) & (freq <= 1 / lo)
        out.append(np.log10(pw[sel].mean() + 1e-6) if sel.any() else 0.0)
    return np.array(out)


def piece_features(im: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Per-window feature vectors, edge-band patches, and piece-level summaries."""
    mask = piece_mask(im)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cols, top, bot = edges(mask)
    if len(cols) < 2 * WIN:
        return [], [], {}
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    white_px = im[inner & (g > np.percentile(g[inner], 60))]
    white = np.median(white_px, axis=0).astype(np.float32) if len(white_px) else np.array([255, 255, 255], np.float32)
    gw = float(white.mean())
    ink = (g < 0.6 * gw) & mask
    hp = g - cv2.medianBlur(g.astype(np.uint8), 5).astype(np.float32)
    paper_only = inner & ~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    noise = float(hp[paper_only].std()) if paper_only.sum() > 100 else 0.0
    sat = float((im[paper_only].min(axis=1) >= 254).mean()) if paper_only.sum() > 100 else 0.0
    x = np.arange(len(cols))
    centre = (top + bot) / 2
    q = np.polyfit(x, centre, 2)
    bow = float(abs(q[0]) * (len(x) / 2) ** 2)
    tilt = float(np.degrees(np.arctan(q[1] + 2 * q[0] * len(x) / 2)))
    width = (bot - top + 1).astype(np.float32)
    feats, patches = [], []
    summary = {"width_mm": float(np.median(width)) / PX_MM, "width_cv": float(width.std() / width.mean()),
               "bow_px": bow, "tilt_deg": abs(tilt), "noise": noise, "paper_white_frac": sat,
               "paper_b_over_r": float(white[0] / max(white[2], 1)), "paper_white": gw}
    prof_all, ink_all, rough_all = [], [], []
    for side in (0, 1):
        e = top if side == 0 else bot
        sgn = 1 if side == 0 else -1               # inward direction in rows
        for w0 in range(0, len(cols) - WIN + 1, WIN):
            sl = slice(w0, w0 + WIN)
            cc, ee = cols[sl], e[sl]
            prof, bratio, inkd = [], [], []
            for d in range(0, 9):
                rr = np.clip(ee + sgn * d, 0, g.shape[0] - 1)
                vals = g[rr, cc]
                keep = vals > 0.6 * gw
                prof.append(np.median(vals[keep]) / gw if keep.sum() > 20 else 1.0)
                if d < 4:
                    b, r = im[rr, cc, 0].astype(np.float32), im[rr, cc, 2].astype(np.float32)
                    bratio.append(np.median((b / np.maximum(r, 1))[keep]) if keep.sum() > 20 else 1.0)
            near = np.mean([ink[np.clip(ee + sgn * d, 0, g.shape[0] - 1), cc].mean() for d in range(0, 4)])
            far = np.mean([ink[np.clip(ee + sgn * d, 0, g.shape[0] - 1), cc].mean() for d in range(8, 21)])
            ink_ratio = (near + 0.002) / (far + 0.002)
            ww = width[sl]
            rough = band_power(ee.astype(np.float64))
            f = np.concatenate([rough, [np.std(np.diff(ee)), ww.mean() / PX_MM, ww.std() / ww.mean()],
                                prof, bratio, [ink_ratio, noise, sat, white[0] / max(white[2], 1), white[1] / max(white[2], 1),
                                               bow, abs(tilt)]])
            feats.append(f)
            prof_all.append(prof); ink_all.append(ink_ratio); rough_all.append(rough)
            # patch: 8 rows outside, 24 inside, paper below
            rc = int(np.median(ee))
            rows = rc + sgn * np.arange(-8, 24)
            if rows.min() < 0 or rows.max() >= g.shape[0]:
                continue
            for half in (cc[:WIN // 2], cc[WIN // 2:]):
                if ink[rows][:, half].mean() < 0.03:
                    patch = im[rows][:, half].astype(np.float32) / white[None, None, :]
                    patches.append((np.clip(patch, 0, 1.3) - 0.5).astype(np.float16))
    summary["edge_profile"] = np.mean(prof_all, axis=0).tolist()
    summary["ink_near_over_far"] = float(np.median(ink_all))
    summary["roughness"] = np.mean(rough_all, axis=0).tolist()
    return feats, patches, summary


FEATURE_NAMES = ([f"rough_{lo}-{hi}px" for lo, hi in BANDS] + ["jag_sd", "width_mm", "width_cv"]
                 + [f"grey_d{d}" for d in range(9)] + [f"b_over_r_d{d}" for d in range(4)]
                 + ["ink_near_over_far", "noise", "paper_white_frac", "paper_b_over_r", "paper_g_over_r", "bow_px", "tilt_deg"])


def featurise(pieces, cache: Path | None = None):
    """Window features X, patches P, groups G (document ids), piece summaries S."""
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], list(zip(z["P"], z["PG"])), z["G"], list(z["S"])
    X, P, PG, G, S = [], [], [], [], []
    for pid, doc, im in pieces:
        f, p, s = piece_features(im)
        if not f:
            continue
        X += f; G += [doc] * len(f)
        P += p; PG += [doc] * len(p)
        S.append(s)
    X, G = np.array(X), np.array(G)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, G=G, P=np.array(P), PG=np.array(PG), S=np.array(S, dtype=object))
    return X, list(zip(P, PG)), G, S


# ----------------------------------------------------------------------------- classifiers

def oof_predictions(make, X, y, g, folds: int = 5) -> np.ndarray:
    """Out-of-fold scores with whole documents (pages) held out."""
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        clf = make()
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict_proba(X[te])[:, 1]
    return pred


def boot_ci(y, pred, g, n: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% interval of the AUC, resampling whole documents."""
    rng = np.random.default_rng(seed)
    groups = np.unique(g)
    idx = {k: np.nonzero(g == k)[0] for k in groups}
    yes = [k for k in groups if y[idx[k][0]] == 1]
    no = [k for k in groups if y[idx[k][0]] == 0]
    aucs = []
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.choice(yes, len(yes))] + [idx[k] for k in rng.choice(no, len(no))])
        aucs.append(roc_auc_score(y[pick], pred[pick]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def compare(A, B, name_a: str, name_b: str, cnn: bool, seed: int = 0) -> dict:
    """Classifiers that try to tell set A (label 1) from set B (label 0)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xa, Pa, Ga, _ = A
    Xb, Pb, Gb, _ = B
    X = np.vstack([Xa, Xb]); y = np.r_[np.ones(len(Xa)), np.zeros(len(Xb))]
    g = np.r_[[name_a + ":" + str(x) for x in Ga], [name_b + ":" + str(x) for x in Gb]]
    edge = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("rough", "jag", "width", "grey", "b_over", "ink"))]
    shape = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("rough", "jag", "width"))]
    models = {
        "gbm_all": (lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15), None),
        "gbm_edge": (lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15), edge),
        "gbm_shape": (lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15), shape),
        "rf_all": (lambda: RandomForestClassifier(300, min_samples_leaf=5, n_jobs=6, random_state=seed), None),
        "logreg_all": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), None),
    }
    out = {"sets": [name_a, name_b], "n_windows": [len(Xa), len(Xb)],
           "n_docs": [len(np.unique(Ga)), len(np.unique(Gb))]}
    for name, (make, cols) in models.items():
        pred = oof_predictions(make, X if cols is None else X[:, cols], y, g)
        auc = roc_auc_score(y, pred)
        out[name] = {"auc": round(float(auc), 4), "ci95": [round(v, 4) for v in boot_ci(y, pred, g, seed=seed)]}
    single = []
    for j, n in enumerate(FEATURE_NAMES):
        a = roc_auc_score(y, X[:, j])
        single.append((n, round(float(max(a, 1 - a)), 3), "higher in " + (name_a if a > 0.5 else name_b)))
    out["most_separating_features"] = sorted(single, key=lambda t: -t[1])[:8]
    if cnn:
        auc, ci, n = cnn_auc(Pa, Pb, seed=seed)
        out["cnn_patches"] = {"auc": round(auc, 4), "ci95": [round(v, 4) for v in ci], "n_patches": n}
    return out


def cnn_auc(Pa, Pb, epochs: int = 5, max_per_class: int = 4000, seed: int = 0):
    """A small CNN on edge-band patches (32 x 128 px, paper below the edge), documents held out."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(6)
    rng = random.Random(seed)
    Pa, Pb = list(Pa), list(Pb)
    rng.shuffle(Pa); rng.shuffle(Pb)
    Pa, Pb = Pa[:max_per_class], Pb[:max_per_class]
    X = np.stack([p for p, _ in Pa + Pb]).astype(np.float32).transpose(0, 3, 1, 2)
    y = np.r_[np.ones(len(Pa)), np.zeros(len(Pb))].astype(np.float32)
    g = np.array(["a:" + str(d) for _, d in Pa] + ["b:" + str(d) for _, d in Pb])
    torch.manual_seed(seed)
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                            nn.Flatten(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 2e-3)
        Xt, yt = torch.from_numpy(X[tr]), torch.from_numpy(y[tr])
        for _ in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 128):
                b = perm[i:i + 128]
                xb = Xt[b]
                if torch.rand(1) < 0.5:
                    xb = torch.flip(xb, dims=[3])          # direction along the edge carries no label
                loss = nn.functional.binary_cross_entropy_with_logits(net(xb).squeeze(1), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred[te] = torch.sigmoid(net(torch.from_numpy(X[te])).squeeze(1)).numpy()
    return float(roc_auc_score(y, pred)), boot_ci(y, pred, g, seed=seed), [len(Pa), len(Pb)]


# ----------------------------------------------------------------------------- visual

def edge_sheet(sets: dict, out: Path, n: int = 6, length: int = 600, seed: int = 0) -> None:
    """1:1 pixels: a stretch of strip (both cut edges) from each set, side by side."""
    cols = []
    for name, pieces in sets.items():
        rng = random.Random(seed)
        pick = rng.sample(pieces, min(n, len(pieces)))
        tiles = []
        for _, _, im in pick:
            m = piece_mask(im)
            c, top, bot = edges(m)
            if len(c) < length:
                continue
            c0 = c[len(c) // 2 - length // 2]
            r0, r1 = max(0, int(top.min()) - 6), min(im.shape[0], int(bot.max()) + 7)
            tile = im[r0:r1, c0:c0 + length]
            tile = cv2.copyMakeBorder(tile, 0, max(0, 150 - tile.shape[0]), 0, 0, cv2.BORDER_CONSTANT,
                                      value=(255, 255, 255))[:150]
            tiles.append(tile)
            tiles.append(np.full((6, length, 3), 255, np.uint8))
        col = np.vstack(tiles)
        label = np.full((28, length, 3), 255, np.uint8)
        cv2.putText(label, name, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cols.append(np.vstack([label, col]))
    h = max(c.shape[0] for c in cols)
    cols = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cols]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(cols), [cv2.IMWRITE_PNG_COMPRESSION, 3] if out.suffix == ".png" else
                [cv2.IMWRITE_JPEG_QUALITY, 95])


# ----------------------------------------------------------------------------- main

def summarise(S: list[dict]) -> dict:
    out = {}
    for k in S[0]:
        v = np.array([s[k] for s in S], dtype=np.float64)
        out[k] = v.mean(axis=0).round(4).tolist()
        if v.ndim == 1:
            out[k + "_p10_p90"] = np.percentile(v, [10, 90]).round(4).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", type=Path, default=ROOT / "data/s_cdip", help="calibration reference (D3)")
    ap.add_argument("--check", type=Path, default=ROOT / "data/s_isri_ocr",
                    help="second real set (D2, same shredder model) for the floor and a held-out check")
    ap.add_argument("--pdfs", type=Path, default=ROOT / "data/sr_gov_pdfs/train")
    ap.add_argument("--tag", default="defaults")
    ap.add_argument("--naive", action="store_true", help="switch every physical effect off (sanity check)")
    ap.add_argument("--initial", action="store_true", help="the pre-calibration hand-set values")
    ap.add_argument("--set", nargs="*", default=[], help="Params overrides, key=value")
    ap.add_argument("--n-real", type=int, default=900)
    ap.add_argument("--n-pages", type=int, default=36)
    ap.add_argument("--strip-mm", type=float, default=None,
                    help="blade pitch; default: D3 median width x FRAY_WIDTH_LOSS, so the measured widths match")
    ap.add_argument("--cnn", action="store_true")
    ap.add_argument("--quick", action="store_true", help="GBM on D3 only, no CNN, no D2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", type=Path, default=ROOT / "runs/calibrate_work")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/calibrate_shredder.json")
    args = ap.parse_args()
    t0 = time.time()
    overrides = dict(NAIVE) if args.naive else dict(INITIAL) if args.initial else {}
    valid = {f.name: f for f in fields(shredder.Params)}
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in valid:
            raise SystemExit(f"unknown parameter {k}")
        overrides[k] = v

    D3 = featurise(load(args.real, args.n_real, args.seed), args.work / f"feat_{args.real.name}_{args.n_real}.npz")
    strip_mm = args.strip_mm or FRAY_WIDTH_LOSS * float(np.median([s["width_mm"] for s in D3[3]]))
    sim_dir = args.work / args.tag
    simulate(args.pdfs, sim_dir, overrides, args.n_pages, strip_mm, args.seed)
    sim_pieces = load(sim_dir, 10 ** 6, args.seed)
    SIM = featurise(sim_pieces)
    res = {"tag": args.tag, "overrides": overrides, "strip_mm": strip_mm,
           "n_pieces": {"D3": len(D3[3]), "sim": len(SIM[3])},
           "sim_vs_D3": compare(D3, SIM, "D3", "sim", args.cnn and not args.quick, args.seed)}
    summ = {"D3": summarise(D3[3]), "sim": summarise(SIM[3])}
    if not args.quick:
        D2 = featurise(load(args.check, args.n_real, args.seed), args.work / f"feat_{args.check.name}_{args.n_real}.npz")
        res["n_pieces"]["D2"] = len(D2[3])
        res["sim_vs_D2"] = compare(D2, SIM, "D2", "sim", args.cnn, args.seed)
        res["floor_D2_vs_D3"] = compare(D2, D3, "D2", "D3", args.cnn, args.seed)
        summ["D2"] = summarise(D2[3])
        edge_sheet({"real D3 (S-CDIP)": load(args.real, 60, args.seed + 1),
                    "real D2 (S-ISRI-OCR)": load(args.check, 60, args.seed + 1),
                    f"simulated ({args.tag})": sim_pieces[:60]},
                   ROOT / f"runs/peek_shred_edges_{args.tag}.png")
    res["summary"] = summ
    res["seconds"] = round(time.time() - t0, 1)
    allres = json.loads(args.out.read_text()) if args.out.exists() else {}
    allres[args.tag] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(allres, indent=1))
    for k, v in res.items():
        if k.startswith(("sim_vs", "floor")):
            print(k, {m: v[m] for m in v if isinstance(v[m], dict)})
            print("   most separating:", v["most_separating_features"][:5])
    for k in summ["D3"]:
        if not k.endswith("p10_p90"):
            for name in summ:
                print(f"{k if name == 'D3' else '':22s} {name:4s} {summ[name][k]}")


if __name__ == "__main__":
    main()
