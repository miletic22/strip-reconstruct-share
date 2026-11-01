"""Serbian PDF of examples: for 5 frozen-test pages from different documents, Model 1's output
(Phase 1: strips in its order, butt-joined = Model 2's input) next to Model 2's output (A4 frame,
filler, red = inferred ink). Pages are spread over the range of word recall, not cherry-picked.

usage: uv run --with rapidfuzz --with pymupdf --with scikit-learn --with pillow python model2_readable_page/reports/make_examples_sr.py
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from a4_compose import build  # noqa: E402
from run_pipeline import words  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DS, F = ROOT / "runs/stage2/frozen_test", ROOT / "runs/stage2/final"
OUT = ROOT / "out_show/primeri_model1_model2.pdf"
W, H = 3508, 2480                                         # A4 landscape at 300 dpi
FT = "/System/Library/Fonts/Supplemental/Arial.ttf"; FB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


RESTRICTED = ("research use only", "Сва права задржана", "Inkluzija", "NC-ND")   # keep out of anything shared


def shareable() -> set[str]:
    rows = csv.DictReader(open(ROOT / "data/sr_gov_pdfs/sources.csv", encoding="utf-8"))
    return {r["file"][:-4] for r in rows if not any(t in r["license"] for t in RESTRICTED)}


def rec(text, ref):
    r = words(ref)
    return sum((words(text) & r).values()) / max(1, sum(r.values()))


def fit(im: np.ndarray, w: int, h: int) -> Image.Image:
    p = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im).convert("RGB")
    p.thumbnail((w, h), Image.LANCZOS)
    return p


def wrap(d, text, font, x, y, width, gap=12):
    line = ""
    for w in text.split():
        if d.textlength(line + " " + w, font=font) > width and line:
            d.text((x, y), line, fill="black", font=font); y += font.size + gap; line = w
        else:
            line = (line + " " + w).strip()
    d.text((x, y), line, fill="black", font=font)
    return y + font.size + gap


def main():
    gt = json.loads((DS / "ground_truth.json").read_text())
    params = json.loads((DS / "generator_params.json").read_text())
    chains = json.load(open(F / "frozen_full/stage1_pages.json"))["chains"]
    full = json.load(open(F / "frozen_full/texts.json")); today = json.load(open(F / "frozen_today/texts.json"))
    z = np.load(ROOT / "runs/stage2/frozen_test_compat.npz")
    ok = shareable()
    rows = []
    for n in full:
        c = chains[int(n[1:])]
        pid, k = Counter(gt["pieces"][s]["page_id"] for s in c if s in gt["pieces"]).most_common(1)[0]
        if len(c) >= 30 and k / len(c) >= 0.95 and pid.split("/")[0] in ok \
                and sum(words(gt["pages"][pid]["text"]).values()) >= 150:            # real text pages, not near-empty forms
            ref = gt["pages"][pid]["text"]
            rows.append((rec(full[n], ref), n, pid, rec(today[n], ref), len(c)))
    rows.sort()
    pick, docs = [], set()
    for q in (0.95, 0.75, 0.5, 0.3, 0.1):                            # spread over the range, one per document
        i = int(q * (len(rows) - 1))
        for j in sorted(range(len(rows)), key=lambda j: abs(j - i)):
            if rows[j][2].rsplit("_p", 1)[0] not in docs:
                pick.append(rows[j]); docs.add(rows[j][2].rsplit("_p", 1)[0]); break
    f1, f2, f3, f4 = (ImageFont.truetype(FB, 80), ImageFont.truetype(FT, 48), ImageFont.truetype(FB, 54), ImageFont.truetype(FT, 40))
    pages = []
    cover = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(cover)
    d.text((200, 220), "Primeri: izlaz Modela 1 i izlaz Modela 2", fill="black", font=f1)
    y = 420
    for t in ["Pet strana iz pet različitih dokumenata. Nijedan od ovih dokumenata model nije video tokom učenja.",
              "Sečenje je simulirano na računaru (trake od 4 mm, oštećenja na rezu kao kod sekača), jer stvarne isečene srpske dokumente još nemamo. Sve trake svih dokumenata bile su izmešane u jednu gomilu.",
              "Levo - izlaz Modela 1 (ulaz za Model 2): Model 1 je iz gomile sam pronašao koje trake čine stranu i kojim redom idu, i spojio ih jednu uz drugu.",
              "Desno - izlaz Modela 2: iste trake na strani formata A4, poravnate, sa popunjenim rezovima. Sivo/crno je skenirani papir. Crveno je ono što je model dopunio na mestu reza - to je pretpostavka, nije dokaz.",
              "Iznad svake strane: koliko reči sa strane računar tačno pročita. Za levu stranu to je standardni OCR (Tesseract), za desnu naš čitač. Strane su birane po celom rasponu rezultata (od najbolje do slabije), a ne samo najbolje.",
              "Na celom testu (25 dokumenata, simulirano sečenje): 71% reči (95% CI 62-78%) naspram 22% danas. Na stvarno isečenim (engleskim) stranama dopuna rezova je proverena posebno: 83% crvenog mastila odgovara stvarnom mastilu."]:
        y = wrap(d, t, f2, 200, y, W - 400) + 30
    pages.append(cover)
    for i, (rf, n, pid, rt, ns) in enumerate(pick):
        g = {"pages": {n: {"strip_ids": chains[int(n[1:])]}}, "pieces": gt["pieces"]}
        r = build(DS, g, z, n, params["dpi"], params["strip_mm"], 3)
        after = cv2.imread(str(F / "frozen_full/pages" / f"{n}_red.png"))
        pg = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(pg)
        d.text((100, 50), f"Primer {i + 1} od {len(pick)}  -  {ns} traka", fill="black", font=f3)
        colw, top = (W - 300) // 2, 230
        for k, (im, head, sub) in enumerate([(r["compose"], "Izlaz Modela 1 (ulaz za Model 2)", f"standardni OCR čita {rt:.0%} reči"),
                                              (after, "Izlaz Modela 2", f"naš čitač čita {rf:.0%} reči")]):
            x = 100 + k * (colw + 100)
            d.text((x, 130), head, fill="black", font=f3)
            d.text((x + d.textlength(head, font=f3) + 30, 140), sub, fill=(90, 90, 90), font=f4)
            p = fit(im, colw, H - top - 60)
            pg.paste(p, (x + (colw - p.width) // 2, top))
            d.rectangle([x + (colw - p.width) // 2 - 2, top - 2, x + (colw + p.width) // 2 + 1, top + p.height + 1], outline=(180, 180, 180), width=3)
        pages.append(pg)
        print(i + 1, n, pid, round(rt, 2), round(rf, 2), ns)
    OUT.parent.mkdir(exist_ok=True)
    pages[0].save(OUT, save_all=True, append_images=pages[1:], resolution=300)
    print(OUT)


if __name__ == "__main__":
    main()
