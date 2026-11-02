"""Paired Tesseract word-recall differences on the 19 real D2 pages, with 95% bootstrap
intervals over pages (seed 0, 5,000 resamples). Reads eval_d2_cv.json (written by
eval_d2.py on the cross-validated fills) and writes d2_paired.json next to it.

    uv run python model2_readable_page/gap_filler/d2_paired.py [model2_readable_page/results/d2/eval_d2_cv.json]"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "model2_readable_page/results/d2/eval_d2_cv.json"
    d = {k: {r["page"]: r["recall"] for r in v} for k, v in json.loads(src.read_text()).items()}
    out = {"source": src.name, "metric": "Tesseract (eng) word recall against the ISRI text", "pairs": {}}
    for base in ("compose (today)", "A4 frame + fit"):
        ks = sorted(set(d["A4 + filler"]) & set(d[base]))
        diff = [d["A4 + filler"][p] - d[base][p] for p in ks]
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(diff) for _ in ks) / len(ks) for _ in range(5000))
        out["pairs"][f"A4 + filler vs {base}"] = {
            "pages": len(ks), "mean_diff": sum(diff) / len(ks), "ci95": [bs[125], bs[4874]],
            "better_pages": sum(x > 0 for x in diff)}
        print(f"A4 + filler vs {base}: {len(ks)} pages | {100 * out['pairs'][f'A4 + filler vs {base}']['mean_diff']:+.1f} points "
              f"({100 * bs[125]:+.1f} to {100 * bs[4874]:+.1f}) | better on {sum(x > 0 for x in diff)}")
    (src.parent / "d2_paired.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
