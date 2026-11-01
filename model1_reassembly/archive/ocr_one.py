import sys, json, subprocess, os
import cv2, numpy as np
from strip.pieces import extract, rotated
from strip import ocr
if __name__ == "__main__":
    ds = sys.argv[1]; gt = json.load(open(f"{ds}/ground_truth.json"))
    for pid, t in list(gt["pieces"].items()):
        if "cyr" in t["doc_id"] and t["strip_index"] == 3:
            p = extract(cv2.imread(f"{ds}/pieces/{pid}.jpg")[..., ::-1], pid)
            if t["flipped"]: p = rotated(p)
            gray = (255 - 255 * p.ink).astype(np.uint8); cv2.imwrite("runs/ocr_one.png", gray)
            print("lines found by layout:", [(l.top, l.bottom) for l in p.lines], "edges", np.median(p.top), np.median(p.bottom))
            env = dict(os.environ, TESSDATA_PREFIX=ocr.TESSDATA)
            for l in ["srp", "srp+srp_latn+eng"]:
                r = subprocess.run(["tesseract", "runs/ocr_one.png", "-", "--psm", "6", "-l", l], capture_output=True, text=True, env=env)
                print(l, "->", r.stdout.strip()[:300], r.stderr.strip()[-200:])
            print(ocr.read_view(p))
            break
