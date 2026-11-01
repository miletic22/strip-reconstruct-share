"""Channel 2: is there a blade-slot signature on real strip-cut shreds?

    uv run python model1_reassembly/physical_tests/blade.py [--out runs/physical/blade.json]

A strip-cut shredder cuts every page with the same blades; a nick or worn spacer
would mark the same slot on every page. If page k's cut c (between strips c and
c + 1 counted from the page's first strip) is made by the same blade on every
page, then features of cut c should agree across pages more than features of
different cuts. Tested (measurement only; ground-truth strip positions are used,
nothing is fitted or tuned):

  width     strip thickness by slot: share of the variance of interior strip widths
            explained by the slot index (one-way ANOVA, F-test), and the mean
            correlation of two pages' width-residual sequences when aligned at slot
            offset 0 vs offsets 1..3 (a page fed one slot over)
  spectrum  log power spectrum of each cut's high-passed contour (a nick on a rotating
            cutter repeats once per turn, at an unknown phase, so the spectrum, not
            the waveform, would carry it): correlation of two pages' spectra for the
            same cut vs different cuts (residuals after the set's mean spectrum)
  xcorr     phase-free match: max over all lags of the normalised cross-correlation of
            two cut contours, same cut vs different cuts on different pages
  rough     contour roughness (rms of the high-passed contour) by cut: ANOVA

Only D1-D3 are real shreds; on simulated sets every effect here is by construction
absent (the simulator has no blade identity) and is not tested.
"""
import argparse
import json

import numpy as np
from scipy.stats import f_oneway, mannwhitneyu

from common import OUT, ROOT, SETS, feats
from strip.contract import GroundTruth
from strip.physical import highpass

SIGMA = 16


def page_table(name):
    f = feats(name)
    ids = [str(x) for x in f["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(ROOT / SETS[name][0] / "ground_truth.json")
    return f, pos, gt


def width_test(f, pos, gt, rng):
    per_page, groups = [], {}
    for pg in gt.pages.values():
        sid = pg.strip_ids
        n = len(sid)
        w = np.full(n, np.nan)
        for k, p in enumerate(sid):
            if p is not None and 0 < k < n - 1:
                w[k] = f["thick"][pos[p]]
        if np.isfinite(w).sum() < 5:
            continue
        w = w - np.nanmedian(w)
        per_page.append(w)
        for k in np.where(np.isfinite(w))[0]:
            groups.setdefault(int(k), []).append(w[k])
    g = [np.array(v) for v in groups.values() if len(v) >= 3]
    F, p = f_oneway(*g)
    allv = np.concatenate(g)
    ss_b = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in g)
    eta2 = ss_b / ((allv - allv.mean()) ** 2).sum()

    def align_corr(off):
        cs = []
        for a in range(len(per_page)):
            for b in range(a + 1, len(per_page)):
                x, y = per_page[a], per_page[b]
                n = min(len(x), len(y) - off) if off >= 0 else min(len(x) + off, len(y))
                xs, ys = (x[:n], y[off:off + n]) if off >= 0 else (x[-off:-off + n], y[:n])
                ok = np.isfinite(xs) & np.isfinite(ys)
                if ok.sum() >= 6 and xs[ok].std() > 0 and ys[ok].std() > 0:
                    cs.append(np.corrcoef(xs[ok], ys[ok])[0, 1])
        return float(np.mean(cs)) if cs else None, len(cs)
    # eta^2 under the null: shuffle slot labels within pages
    null = []
    for _ in range(200):
        gg = {}
        for w in per_page:
            k = np.where(np.isfinite(w))[0]
            for kk, v in zip(rng.permutation(k), w[k]):
                gg.setdefault(int(kk), []).append(v)
        gv = [np.array(v) for v in gg.values() if len(v) >= 3]
        av = np.concatenate(gv)
        null.append(sum(len(v) * (v.mean() - av.mean()) ** 2 for v in gv) / ((av - av.mean()) ** 2).sum())
    widths = np.concatenate([w[np.isfinite(w)] for w in per_page])
    return {"slots": len(g), "anova_F": float(F), "anova_p": float(p), "eta2": float(eta2),
            "eta2_null_95": float(np.percentile(null, 95)), "eta2_null_mean": float(np.mean(null)),
            "width_resid_sd_px": float(widths.std()),
            "page_corr_by_offset": {off: align_corr(off) for off in (0, 1, -1, 2, -2, 3)}}


def cut_signals(f, pos, gt):
    """Per (page, cut index c): the cut's high-passed contour (bottom of strip c and top
    of strip c + 1 averaged where both are present)."""
    bh, th = highpass(f["bottom"], SIGMA), highpass(f["top"], SIGMA)
    cuts = []
    for pg in gt.pages.values():
        sid = pg.strip_ids
        for c in range(len(sid) - 1):
            a, b = sid[c], sid[c + 1]
            if a is None or b is None:
                continue
            s = bh[pos[a]] + th[pos[b]]
            if np.linalg.norm(s) > 0:
                cuts.append((pg.page_id, c, s / np.linalg.norm(s)))
    return cuts


def spectrum_tests(cuts, rng, n_pairs=20000):
    L = 2048
    specs = []
    for _, _, s in cuts:
        nz = np.where(s != 0)[0]
        x = s[nz[0]:nz[-1] + 1][:L]
        x = np.pad(x, (0, L - len(x)))
        p = np.abs(np.fft.rfft(x * np.hanning(L))) ** 2
        # bands with a period from 16 to 512 px, log-binned
        fr = np.fft.rfftfreq(L)
        edges = np.geomspace(1 / 512, 1 / 16, 17)
        specs.append([np.log(p[(fr >= lo) & (fr < hi)].mean() + 1e-12) for lo, hi in zip(edges, edges[1:])])
    S = np.array(specs)
    S = S - S.mean(0)
    S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    page = np.array([c[0] for c in cuts])
    k = np.array([c[1] for c in cuts])
    same, diff = [], []
    i = rng.integers(0, len(cuts), n_pairs * 4)
    j = rng.integers(0, len(cuts), n_pairs * 4)
    for a, b in zip(i, j):
        if page[a] == page[b]:
            continue
        v = float(S[a] @ S[b] / S.shape[1])
        (same if k[a] == k[b] else diff).append(v)
    # all same-cut pairs (they are rare in random draws)
    by_k = {}
    for idx, kk in enumerate(k):
        by_k.setdefault(int(kk), []).append(idx)
    same = []
    for kk, idx in by_k.items():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                if page[idx[x]] != page[idx[y]]:
                    same.append(float(S[idx[x]] @ S[idx[y]] / S.shape[1]))
    # by slot distance: a blade mark is specific to its slot, a layout effect (margins,
    # text at the cut) changes smoothly over neighbouring slots
    by_dk = {}
    a_all = rng.integers(0, len(cuts), 400_000)
    b_all = rng.integers(0, len(cuts), 400_000)
    ok = page[a_all] != page[b_all]
    dk = np.abs(k[a_all] - k[b_all])
    v = (S[a_all] * S[b_all]).sum(1) / S.shape[1]
    for d in (1, 2, 3, 5, 8):
        sel = ok & (dk == d)
        by_dk[d] = float(v[sel].mean())
    by_dk["far(>=10)"] = float(v[ok & (dk >= 10)].mean())
    return {"same_cut_mean": float(np.mean(same)), "diff_cut_mean": float(np.mean(diff)), "by_slot_distance": by_dk,
            "n_same": len(same), "n_diff": len(diff),
            "mannwhitney_p_same_gt_diff": float(mannwhitneyu(same, diff, alternative="greater").pvalue)}


def xcorr_tests(cuts, rng, n_pairs=3000):
    page = np.array([c[0] for c in cuts])
    k = np.array([c[1] for c in cuts])
    L = 4096

    def fx(s):
        return np.fft.rfft(np.pad(s, (0, L - len(s)))[:L])
    F = [fx(c[2]) for c in cuts]

    def best(a, b):
        return float(np.fft.irfft(F[a] * np.conj(F[b]), L).max())
    same, diff = [], []
    by_k = {}
    for idx, kk in enumerate(k):
        by_k.setdefault(int(kk), []).append(idx)
    cand = [(a, b) for idx in by_k.values() for x, a in enumerate(idx) for b in idx[x + 1:] if page[a] != page[b]]
    for t in rng.permutation(len(cand))[:n_pairs]:
        same.append(best(*cand[t]))
    while len(diff) < n_pairs:
        a, b = rng.integers(0, len(cuts), 2)
        if page[a] != page[b] and k[a] != k[b]:
            diff.append(best(a, b))
    return {"same_cut_mean": float(np.mean(same)), "diff_cut_mean": float(np.mean(diff)),
            "mannwhitney_p_same_gt_diff": float(mannwhitneyu(same, diff, alternative="greater").pvalue)}


def rough_test(cuts, f, pos, gt):
    """rms of the high-passed bottom contour per cut index (log, z-scored within the
    page). A slot effect could just be a trend over the page (edges vs middle), so the
    test is repeated on residuals after a quadratic in the relative cut position, and
    the interior cuts (2nd to 3rd from last) only."""
    from scipy.ndimage import gaussian_filter1d
    rows = []
    for pg in gt.pages.values():
        sid = pg.strip_ids
        n = len(sid)
        vals = []
        for c in range(n - 1):
            a = sid[c]
            if a is None:
                continue
            x = f["bottom"][pos[a]]
            x = x[np.isfinite(x)][20:-20]
            if len(x) < 100:
                continue
            vals.append((c, c / (n - 1), np.log(np.std(x - gaussian_filter1d(x, SIGMA)) + 1e-3), n))
        if len(vals) > 5:
            v = np.array(vals)
            v[:, 2] = (v[:, 2] - v[:, 2].mean()) / (v[:, 2].std() + 1e-9)
            rows.append(v)
    R = np.concatenate(rows)
    out = {}
    for tag, keep in (("all", np.ones(len(R), bool)), ("interior", (R[:, 0] >= 2) & (R[:, 0] <= R[:, 3] - 4))):
        r = R[keep]
        trend = np.polyval(np.polyfit(r[:, 1], r[:, 2], 2), r[:, 1])
        for kind, y in (("raw", r[:, 2]), ("detrended", r[:, 2] - trend)):
            g = [y[r[:, 0] == c] for c in np.unique(r[:, 0]) if (r[:, 0] == c).sum() >= 3]
            F, p = f_oneway(*g)
            out[f"{tag}_{kind}"] = {"anova_F": float(F), "anova_p": float(p), "slots": len(g)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "blade.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for name in ("s_cdip", "s_isri_ocr", "s_marques"):
        f, pos, gt = page_table(name)
        r = {"width": width_test(f, pos, gt, rng)}
        if name != "s_marques":           # D1: rectangular crops, no contour
            cuts = cut_signals(f, pos, gt)
            r["n_cuts"] = len(cuts)
            r["spectrum"] = spectrum_tests(cuts, rng)
            r["xcorr"] = xcorr_tests(cuts, rng)
            r["rough"] = rough_test(cuts, f, pos, gt)
        res[name] = r
        print(name, json.dumps(r, indent=1), flush=True)
    open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
