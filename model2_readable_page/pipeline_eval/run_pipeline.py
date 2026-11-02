"""Stage 1 -> Stage 2 end to end on one shred set, with switches for ablations.

  1. order    true (ground-truth order: the ceiling) | stage1 (EdgeNet compat ->
              Phase 1's solve_pages: nothing from the truth)
  2. page     a4_compose.build: page frame, per-strip stretch fit, cut edges lifted
  3. filler   none | a checkpoint (fill_train.UNet) over the gaps, inferred ink kept apart
  4. reading  lines found on the page (e2e.find_lines), CRNN (train_lines)
  5. words    none | lex (SrbAI lexicon nearest) | lm (image + gpt2-orao) | lm+sm (also split/merge)

Inputs at inference: the scans (manifest.json, pieces/), the scan dpi from manifest.json and
the shredder's nominal strip width (--strip-mm; without it, estimated from the strips). The
simulator's generator_params.json is not read.

Scores, all against the source PDFs' text (ground_truth.json; scoring only):
  pile    the whole pile's words as one bag (fragments and merged pages count wherever read)
  docs    per document: words read on page images whose strips mostly come from that document;
          median and pooled recall with 95% CIs by bootstrap over documents
Writes <out>/result.json, texts.json and per page image, in <out>/pages/:
  <name>_red.png   the filled page, ink the filler added in red (for people)
  <name>_a4.png    the same strips on the A4 frame with no filler pixels (with a filler only)
  <name>_zone.png  white where the filler wrote pixels, red or not (with a filler only)
The text in texts.json is read from the filled page, so it includes what the filler inferred.

usage (from repo root):
  uv run --with rapidfuzz --with pymupdf --with transformers --with scikit-learn python \
      model2_readable_page/pipeline_eval/run_pipeline.py --set runs/stage2/kill_dev --order stage1 --filler models/stage2/fill_v3.pt \
      --words lm+sm --out runs/stage2/pipe/kill_dev_full
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from a4_compose import build  # noqa: E402
from e2e import cut, find_lines  # noqa: E402
from fill_train import UNet, fill_page, paint  # noqa: E402
from lexicon_fix import Lexicon, heldout  # noqa: E402
from strip.weights import torch_load  # noqa: E402
from lm_fix import LM, ORAO, candidates, span_candidates  # noqa: E402
from train_lines import CRNN, H, ROOT, decode  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402

WORD = re.compile(r"\w+")
PY = ["uv", "run", "--with", "rapidfuzz", "--with", "pymupdf", "--with", "scikit-learn", "python"]


def words(s: str) -> Counter:
    return Counter(w.lower() for w in WORD.findall(s) if len(w) > 1)


def boot_ci(num, den, B=5000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), (B, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(num.sum() / max(den.sum(), 1)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def stage1(ds: Path, out: Path, compat: Path) -> Path:
    """Stage 1's own pages: compat -> Phase 1's page grouping (global_solve.solve_pages via
    phase1_pages.py; it beat assemble_pages.py end to end on the dev pile, pile recall 0.550
    against 0.521)."""
    if not compat.exists():
        subprocess.run(["uv", "run", "python", "-m", "strip.deep.compat", str(ds), str(compat), "--edgenet",
                        "models/deep/edgenet_s0.pt", "--calibration", "models/deep/calibration_s0tta.json"],
                       check=True, cwd=ROOT)
    pages = out / "stage1_pages.json"
    if not pages.exists():
        subprocess.run(["uv", "run", "python", "model2_readable_page/pipeline_eval/phase1_pages.py", "--set", str(ds), "--compat",
                        str(compat), "--mine", "", "--out", str(pages)], check=True, cwd=ROOT)
    return pages


class Reader:
    def __init__(self, path: Path, dev):
        ck = torch_load(path)
        self.cs = ck["charset"]; self.idx = {c: i + 1 for i, c in enumerate(self.cs)}
        self.m = CRNN(len(self.cs) + 1); self.m.load_state_dict(ck["model"]); self.m.to(dev).eval(); self.dev = dev

    @torch.no_grad()
    def read(self, crop: np.ndarray):
        im = cv2.resize(crop, (max(8, round(crop.shape[1] * H / crop.shape[0])), H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(1.0 - im.astype(np.float32) / 255.0)[None, None].to(self.dev)
        lp = self.m(x).log_softmax(-1)
        return decode(lp, [lp.shape[1]], self.cs)[0], lp[0].float().cpu()

    def ctc_ll(self, logp, texts):
        out = []
        for t in texts:
            y = [self.idx[c] for c in t if c in self.idx]
            if not y or len(y) > logp.shape[0]:
                out.append(-1e9); continue
            out.append(-F.ctc_loss(logp[:, None], torch.tensor([y]), torch.tensor([logp.shape[0]]),
                                   torch.tensor([len(y)]), reduction="sum", zero_infinity=True).item())
        return np.array(out)


def window_orientation(page: np.ndarray, n: int, reader: "Reader", win: int = 8) -> np.ndarray:
    """Per strip, +1 if the text around it reads better upright than turned 180 degrees
    (the CRNN's mean best log-probability per step), -1 if worse, 0 if no text: windows of
    `win` strips across the page (strip k sits at columns k*pitch .. (k+1)*pitch)."""
    W = page.shape[1]
    pitch = W / n
    out = np.zeros(n)
    for k0 in range(0, n, win):
        x0, x1 = int(k0 * pitch), int(min(W, (k0 + win) * pitch))
        band = page[:, x0:x1]
        diff = 0.0
        for b in find_lines(band)[:40]:
            c = cut(band, b)
            if c is None or c.shape[1] < 40:
                continue
            _, lp_up = reader.read(c)
            _, lp_dn = reader.read(np.ascontiguousarray(c[::-1, ::-1]))
            diff += float(lp_up.max(1).values.mean() - lp_dn.max(1).values.mean())
        out[k0:k0 + win] = np.sign(diff)
    return out


def split_by_orientation(strips: list, orient: np.ndarray) -> list[tuple[list, bool]]:
    """Runs of strips with one orientation (no-text strips join their neighbours); a run
    read upside down is returned turned: reversed order, flagged to rotate each strip."""
    o = orient.copy()
    for k in range(len(o)):                                   # fill unknowns from the left, then the right
        if o[k] == 0 and k:
            o[k] = o[k - 1]
    for k in range(len(o) - 2, -1, -1):
        if o[k] == 0:
            o[k] = o[k + 1]
    runs, start = [], 0
    for k in range(1, len(o) + 1):
        if k == len(o) or o[k] != o[start]:
            seg = strips[start:k]
            runs.append((seg[::-1], True) if o[start] < 0 else (seg, False))
            start = k
    return runs


def correct(line: str, logp, mode: str, lex, lm, reader, k: int = 8) -> str:
    if mode == "none":
        return line
    if mode == "lex":
        return WORD.sub(lambda m: lex.fix(m.group(0)), line)
    doubt = [m for m in WORD.finditer(line) if len(m.group(0)) >= 4 and not any(c.isdigit() for c in m.group(0))
             and m.group(0).lower() not in lex.words]
    cur = line
    for m in reversed(doubt):
        if mode == "lm+sm":
            variants = list(dict.fromkeys(cur[:st] + c + cur[en:] for st, en, c in span_candidates(lex, cur, m, k)))
        else:
            w = m.group(0)
            variants = [cur[:m.start()] + c + cur[m.end():] for c in [w] + [c for c in candidates(lex, w, k) if c != w]]
        s = reader.ctc_ll(logp, variants) + lm.loglik(variants)
        cur = variants[int(np.argmax(s))]
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--order", default="stage1", choices=["true", "stage1"])
    ap.add_argument("--compat", default="", help="default runs/stage2/<set name>_compat.npz")
    ap.add_argument("--filler", default="models/stage2/fill_v3.pt", help="checkpoint, or none")
    ap.add_argument("--reader", default="models/stage2/rec_v3.pt", help="CRNN checkpoint, or tesseract")
    ap.add_argument("--words", default="lm+sm", choices=["none", "lex", "lm", "lm+sm"])
    ap.add_argument("--min_chain", type=int, default=3, help="Stage 1 groups shorter than this are not rendered")
    ap.add_argument("--orient", action="store_true", help="check each page group's orientation by reading it "
                    "both ways up; split where it changes and turn upside-down runs (piles with turned strips)")
    ap.add_argument("--solution", default="", help="use this Stage 1 page solution (chains, flipped) as is, e.g. "
                    "runs/scale/sr_pile10k_solution.json; shifts then come from EdgeNet per group")
    ap.add_argument("--strip-mm", type=float, default=None, help="the shredder's nominal strip width in mm "
                    "(known from its model); default: estimated per page from the strips' median width")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    (out / "pages").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gt = json.loads((ds / "ground_truth.json").read_text())
    dpi = json.loads((ds / "manifest.json").read_text())["scenario"]["dpi"]   # the scanner's setting
    strip_mm = a.strip_mm
    compat = ROOT / (a.compat or f"runs/stage2/{ds.name}_compat.npz")
    pg_of = {p: v["page_id"] for p, v in gt["pieces"].items()}
    turned, edgenet = frozenset(), None
    if a.solution:
        sol = json.loads((ROOT / a.solution).read_text())
        groups = {f"g{i:04d}": c for i, c in enumerate(sol["chains"]) if len(c) >= a.min_chain}
        turned = frozenset(sol.get("flipped", []))
        from strip.deep.train import load_edgenet
        edgenet = load_edgenet(ROOT / "models/deep/edgenet_s0.pt", torch.device("mps" if torch.backends.mps.is_available() else "cpu"))
    elif a.order == "true":
        groups = {k: v["strip_ids"] for k, v in gt["pages"].items() if "#" not in k and len([s for s in v["strip_ids"] if s]) > 2}
    else:
        sol = json.loads(stage1(ds, out, compat).read_text())
        groups = {}
        for i, c in enumerate(sol["chains"]):
            if len(c) >= a.min_chain:
                groups[f"g{i:04d}"] = c
    z = np.load(compat) if compat.exists() else None
    if z is None and edgenet is None:                                                       # true order still needs EdgeNet's shifts
        subprocess.run(["uv", "run", "python", "-m", "strip.deep.compat", str(ds), str(compat), "--edgenet",
                        "models/deep/edgenet_s0.pt", "--calibration", "models/deep/calibration_s0tta.json"],
                       check=True, cwd=ROOT)
        z = np.load(compat)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    filler = None
    if a.filler != "none":
        filler = UNet(); filler.load_state_dict(torch_load(ROOT / a.filler)); filler.to(dev).eval()
    reader = None if a.reader == "tesseract" else Reader(ROOT / a.reader, dev)
    if reader is None and (a.orient or a.words != "none"):
        reader = Reader(ROOT / "models/stage2/rec_v3.pt", dev)       # for orientation/CTC only
    lex = lm = None
    if a.words != "none":
        train = [f for f in sorted((ROOT / "data/sr_gov_pdfs/train").glob("*.pdf")) if not heldout(f.name.rsplit("_p", 1)[0])]
        lex = Lexicon(train)
        if a.words.startswith("lm"):
            lm = LM(ORAO, dev)
    texts, doc_of = {}, {}
    if a.orient:                                                        # piles with turned strips
        regrouped, turned = {}, set(turned)
        for name, strips in sorted(groups.items()):
            g = {"pages": {name: {"strip_ids": strips}}, "pieces": gt["pieces"]}
            try:
                r = build(ds, g, z, name, dpi, strip_mm, 3, turned=frozenset(turned), edgenet=edgenet)
            except Exception:
                continue
            runs = split_by_orientation(strips, window_orientation(r["a4_fit"], len(strips), reader))
            for j, (seg, flip) in enumerate(runs):
                if flip:
                    turned ^= set(seg)                                  # turn each strip of the run
                if len(seg) >= 3:
                    regrouped[f"{name}.{j}"] = seg
        print(f"orientation: {len(groups)} groups -> {len(regrouped)} upright runs", flush=True)
        groups, turned = regrouped, frozenset(turned)
    for gi, (name, strips) in enumerate(sorted(groups.items())):
        g = {"pages": {name: {"strip_ids": strips}}, "pieces": gt["pieces"]}
        try:
            r = build(ds, g, z, name, dpi, strip_mm, 3, turned=turned, edgenet=edgenet)
        except Exception as e:                                         # e.g. a group of blank strips
            print(f"{name}: skipped ({type(e).__name__})", flush=True)
            continue
        img, cover = r["a4_fit"], r["a4_cover"]
        page = img
        if filler is not None:
            filled, zone = fill_page(filler, img, cover, dev)
            cv2.imwrite(str(out / "pages" / f"{name}_red.png"), paint(img, filled, zone))
            cv2.imwrite(str(out / "pages" / f"{name}_a4.png"), img)                 # the strips alone, no network pixels
            cv2.imwrite(str(out / "pages" / f"{name}_zone.png"), zone.astype(np.uint8) * 255)  # every pixel the filler wrote
            page = filled                                                # the reader reads the filled page
        else:
            cv2.imwrite(str(out / "pages" / f"{name}_red.png"), img)
        if a.reader == "tesseract":                                     # today's reader, whole page
            from e2e import tess_page
            texts[name] = tess_page(r["compose"])[0]                    # Stage 1's butt-joined page, no Stage 2
            votes = Counter(pg_of[s].rsplit("/p", 1)[0].rsplit("_p", 1)[0] for s in strips if s)
            doc_of[name] = votes.most_common(1)[0][0]
            continue
        lines = []
        for b in sorted(find_lines(page), key=lambda b: (round(b[1] / 30), b[0])):
            c = cut(page, b)
            if c is None:
                continue
            raw, lp = reader.read(c)
            lines.append(normalize_script(correct(normalize_script(raw), lp, a.words, lex, lm, reader)))
        texts[name] = "\n".join(lines)
        votes = Counter(pg_of[s].rsplit("/p", 1)[0].rsplit("_p", 1)[0] for s in strips if s)
        doc_of[name] = votes.most_common(1)[0][0]
        if gi % 10 == 0:
            print(f"{gi + 1}/{len(groups)} page images ({time.time() - t0:.0f}s)", flush=True)

    ref_pages = {k: v["text"] for k, v in gt["pages"].items() if "#" not in k and v["text"].strip()}
    ref_doc = defaultdict(Counter)
    for k, t in ref_pages.items():
        ref_doc[k.rsplit("/p", 1)[0].rsplit("_p", 1)[0]] += words(t)
    pile_ref = sum(ref_doc.values(), Counter())
    pile_hyp = sum((words(t) for t in texts.values()), Counter())
    hyp_doc = defaultdict(Counter)
    for n, t in texts.items():
        hyp_doc[doc_of[n]] += words(t)
    docs = sorted(ref_doc)
    num = [sum((ref_doc[d] & hyp_doc[d]).values()) for d in docs]
    den = [sum(ref_doc[d].values()) for d in docs]
    per = np.array(num) / np.maximum(den, 1)
    res = {"set": a.set, "order": a.order, "filler": a.filler, "words": a.words, "page_images": len(texts),
           "pile_recall": sum((pile_ref & pile_hyp).values()) / sum(pile_ref.values()),
           "pile_precision": sum((pile_ref & pile_hyp).values()) / max(1, sum(pile_hyp.values())),
           "doc_recall_pooled": boot_ci(num, den),
           "doc_recall_median": float(np.median(per)), "docs": len(docs),
           "doc_recall": dict(zip(docs, per.round(4).tolist())), "seconds": round(time.time() - t0)}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    (out / "texts.json").write_text(json.dumps(texts, ensure_ascii=False))
    p = res["doc_recall_pooled"]
    print(f"{a.set} order={a.order} filler={Path(a.filler).parent.name or a.filler} words={a.words}: "
          f"{len(texts)} page images | pile recall {res['pile_recall']:.3f} precision {res['pile_precision']:.3f} | "
          f"document recall {p[0]:.3f} (95% CI {p[1]:.3f}-{p[2]:.3f}), median {res['doc_recall_median']:.3f} over {len(docs)} docs")


if __name__ == "__main__":
    main()
