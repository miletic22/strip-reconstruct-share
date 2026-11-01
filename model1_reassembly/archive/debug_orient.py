import json, subprocess, sys, tempfile
import cv2, numpy as np
from strip.pieces import extract

if __name__ == "__main__":
    ds = sys.argv[1]
    gt = json.load(open(f"{ds}/ground_truth.json"))
    for pid, t in list(gt["pieces"].items())[:12]:
        p = extract(cv2.imread(f"{ds}/pieces/{pid}.jpg")[..., ::-1], pid)
        med_t, med_b = np.median(p.top), np.median(p.bottom)
        elig = [ln for ln in p.lines if not (ln.top <= med_t + 2 or ln.bottom >= med_b - 2)]
        spans = [(ln.top, ln.core_top, ln.core_bottom, ln.bottom) for ln in p.lines]
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            cv2.imwrite(f.name, p.rgb[..., ::-1].astype(np.uint8))
            osd = subprocess.run(["tesseract", f.name, "-", "--psm", "0"], capture_output=True, text=True)
        rot = [l for l in osd.stdout.splitlines() if l.startswith(("Rotate", "Orientation conf"))]
        print(t["flipped"], p.flipped, f"h={p.rgb.shape[0]} edges=({med_t:.0f},{med_b:.0f})", "lines", spans, "eligible", len(elig), rot or osd.stderr.strip()[-60:])
