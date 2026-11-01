"""Where does reconstruction hold? One variable at a time, everything else at the
Serbian 4 mm benchmark settings (--drop-blank, upright, seed 11), the v1 model
(models/deep/edgenet_s0.pt) and its calibration (runs/deep/s0tta), no tuning.

    uv run python model1_reassembly/single_page/usability_map.py build    # datasets under runs/usability/sets
    uv run python model1_reassembly/single_page/usability_map.py run      # compat + bench per set
    uv run --with matplotlib python model1_reassembly/single_page/usability_map.py report [fig.png]

Sweeps:
  font   real Serbian text of the frozen test pages, laid out by headless Chrome in
         Times New Roman at 7-16 pt, 10 A4 pages per size
  width  the 59 frozen test pages cut at 2-8 mm
  dpi    the 4 mm test pieces scanned at a lower resolution: downsampled to D dpi
         and resampled back to 300 dpi, as a pipeline would before scoring
  jpeg   the 4 mm test pieces re-saved at JPEG quality Q"""
import html
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path("runs/usability")
SETS = OUT / "sets"
TEST = Path("data/sr_gov_pdfs/test")
BASE = Path("runs/deep/sr_test_4mm")               # the 4 mm benchmark set (pieces at 300 dpi)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT_PT = [7, 8, 9, 10, 11, 12, 14, 16]
WIDTH_MM = [2, 3, 4, 5, 6, 8]
DPI = [100, 150, 200, 300]
JPEG = [95, 75, 50, 30, 15]
ENV = {**os.environ, "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.5", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.4"}
SHRED = ["--drop-blank", "true", "--seed", "11", "--workers", "8"]


def sh(*a, done: Path | None = None):
    """Run a module; `done` is a file whose appearance means the work is finished (the
    shredder can hang at exit in onnxruntime's teardown, so it is killed then)."""
    import time
    p = subprocess.Popen(["uv", "run", "python", *map(str, a)], env=ENV,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seen = None
    while p.poll() is None:
        time.sleep(5)
        if done is not None and done.exists():
            seen = seen or time.time()
            if time.time() - seen > 60:
                subprocess.run(["pkill", "-f", str(a[1])])
                p.wait()
                return
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, a)


def font_pdfs() -> Path:
    import pymupdf
    text = []
    for pdf in sorted(TEST.glob("*.pdf")):
        with pymupdf.open(pdf) as d:
            text += [b[4].replace("\n", " ").strip() for b in d[0].get_text("blocks") if b[4].strip()]
    body = "".join(f"<p>{html.escape(t)}</p>" for t in text)
    pdir = OUT / "font_pdf"
    pdir.mkdir(parents=True, exist_ok=True)
    for pt in FONT_PT:
        hp = pdir / f"f{pt}.html"
        hp.write_text(f"""<!doctype html><html lang="sr"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 22mm 20mm; }} body {{ font-family: 'Times New Roman'; font-size: {pt}pt;
line-height: 1.3; text-align: justify; }} p {{ margin: 0 0 {pt * 0.5:.1f}pt; }}</style></head><body>{body}</body></html>""",
                      encoding="utf-8")
        full = pdir / f"f{pt}_full.pdf"
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={full}", hp.resolve().as_uri()], check=True, capture_output=True)
        src, out = pymupdf.open(full), pymupdf.open()
        out.insert_pdf(src, from_page=0, to_page=9)
        (pdir / str(pt)).mkdir(exist_ok=True)
        out.save(pdir / str(pt) / f"font{pt}.pdf")
    return pdir


def degrade(name: str, fn) -> None:
    ds = SETS / name
    if ds.exists():
        return
    shutil.copytree(BASE, ds)
    for f in (ds / "pieces").glob("*.jpg"):
        fn(f)


def build():
    SETS.mkdir(parents=True, exist_ok=True)
    pdir = font_pdfs()
    for pt in FONT_PT:
        if not (SETS / f"font_{pt}").exists():
            sh("-m", "strip.shredder", pdir / str(pt), SETS / f"font_{pt}", "--strip-mm", "4", *SHRED, done=SETS / f"font_{pt}" / "manifest.json")
    for mm in WIDTH_MM:
        if not (SETS / f"width_{mm}").exists():
            sh("-m", "strip.shredder", TEST, SETS / f"width_{mm}", "--strip-mm", str(mm), *SHRED, done=SETS / f"width_{mm}" / "manifest.json")
    for d in DPI:
        def down(f, d=d):
            im = cv2.imread(str(f))
            h, w = im.shape[:2]
            s = d / 300
            lo = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(f), cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])
        degrade(f"dpi_{d}", down)
    for q in JPEG:
        degrade(f"jpeg_{q}", lambda f, q=q: cv2.imwrite(str(f), cv2.imread(str(f)), [cv2.IMWRITE_JPEG_QUALITY, q]))


def run():
    sys.path.insert(0, "src")
    from strip.deep.compat import recalibrate
    for ds in sorted(SETS.iterdir()):
        bench = OUT / "bench" / f"{ds.name}.json"
        if bench.exists():
            continue
        bench.parent.mkdir(exist_ok=True)
        raw, cal = OUT / "compat" / f"{ds.name}_raw.npz", OUT / "compat" / f"{ds.name}.npz"
        raw.parent.mkdir(exist_ok=True)
        sh("-m", "strip.deep.compat", ds, raw, "--edgenet", "models/deep/edgenet_s0.pt", "--calibration", "none", done=raw)
        recalibrate(raw, cal, Path("runs/deep/s0tta/calibration.json"))
        sh("-m", "strip.deep.bench", ds, cal, "--mixed", "--out", bench, done=bench)
        raw.unlink(); cal.unlink()
        print("done", ds.name, flush=True)


def report():
    res = {}
    for f in sorted((OUT / "bench").glob("*.json")):
        r = next(iter(json.loads(f.read_text())["rows"].values()))
        gt = json.loads((SETS / f.stem / "ground_truth.json").read_text())
        res[f.stem] = {"single": r["single_tsp"]["mean"], "sd": r["single_tsp"]["sd"],
                       "perfect": r["single_tsp"]["perfect_pages"], "top1": 100 * r["standalone"]["same1"],
                       "mixed": 100 * r["mixed_tsp"]["neighbor_accuracy"],
                       "review_999": 100 * r["mixed_tsp"]["review"]["review_for_0.999"],
                       "pages": r["single_tsp"]["n_pages"], "strips": len(gt["pieces"])}
    (OUT / "map.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:10s} pages {v['pages']:3d} strips {v['strips']:5d} single {v['single']:5.1f} "
              f"perfect {100 * v['perfect']:4.0f}% top1 {v['top1']:5.1f} mixed {v['mixed']:5.1f} review {v['review_999']:5.1f}")
    if len(sys.argv) > 2:
        figure(res, Path(sys.argv[2]))


def figure(res: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 2})
    panels = [("font", FONT_PT, "font size (pt)"), ("width", WIDTH_MM, "strip width (mm)"),
              ("dpi", DPI, "scan resolution (dpi)"), ("jpeg", JPEG, "JPEG quality")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for ax, (key, xs, label) in zip(axes, panels):
        xs = [x for x in xs if f"{key}_{x}" in res]
        ax.plot(xs, [res[f"{key}_{x}"]["single"] for x in xs], color=BLUE, marker="o", markersize=5, label="single page")
        ax.plot(xs, [res[f"{key}_{x}"]["top1"] for x in xs], color=ORANGE, marker="s", markersize=5, label="first choice correct")
        ax.set_xlabel(label); ax.set_ylim(0, 102)
        if key == "jpeg":
            ax.invert_xaxis()
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    {"build": build, "run": run, "report": report}[sys.argv[1]]()
