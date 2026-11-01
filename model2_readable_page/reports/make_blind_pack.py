"""Blind-reading pack: 12 frozen-test page images from the final system for people to transcribe.

The reader sees only the page image (scan grey, inferred ink red) and an instruction sheet; the key
(which source page each image is, and its reference text) goes to a separate file for scoring.
Scoring later: word recall of the human transcript against the key, as in run_pipeline.

usage: uv run --with pillow python model2_readable_page/reports/make_blind_pack.py
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/stage2/final/frozen_full"
OUT = ROOT / "runs/stage2/final/blind_pack"
N, SEED = 12, 11

INTRO = ["Uputstvo za čitaoca",
         "",
         "Svaka sledeća strana je jedna strana dokumenta sastavljena iz isečenih traka.",
         "Sivo je skenirani papir. Crveno je ono što je model dopunio na mestima reza.",
         "Crveno nije sigurno - to je pretpostavka modela.",
         "",
         "Za svaku stranu prepišite tekst koji možete da pročitate, red po red.",
         "Reč koju ne možete da pročitate zamenite znakom ?.",
         "Ne pogađajte iz konteksta ako slovo ne vidite.",
         "Zabeležite vreme koje vam je trebalo po strani.",
         "",
         "Oznaka strane (npr. S03) je u gornjem levom uglu."]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.load(open(ROOT / "runs/stage2/frozen_test/ground_truth.json"))
    chains = json.load(open(RUN / "stage1_pages.json"))["chains"]
    names = sorted(n for n in (p.stem[:-4] for p in (RUN / "pages").glob("*_red.png")) if len(chains[int(n[1:])]) >= 20)   # whole pages, not fragments
    pick = random.Random(SEED).sample(names, N)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 40)
    sheet = Image.new("RGB", (2480, 3508), "white"); d = ImageDraw.Draw(sheet)
    for i, line in enumerate(INTRO):
        d.text((200, 300 + 70 * i), line, fill="black", font=font)
    pages, key = [sheet], {}
    for j, n in enumerate(pick):
        im = Image.open(RUN / "pages" / f"{n}_red.png").convert("RGB")
        ImageDraw.Draw(im).text((20, 10), f"S{j + 1:02d}", fill=(0, 0, 0), font=font)
        pages.append(im)
        votes = Counter(gt["pieces"][s]["page_id"] for s in chains[int(n[1:])] if s in gt["pieces"])
        pid, k = votes.most_common(1)[0]
        key[f"S{j + 1:02d}"] = {"group": n, "page_id": pid, "strips_from_page": k,
                                "strips_in_image": len(chains[int(n[1:])]), "reference_text": gt["pages"][pid]["text"]}
    pages[0].save(OUT / "citanje_naslepo.pdf", save_all=True, append_images=pages[1:], resolution=300)
    (OUT / "KEY_do_not_give_to_readers.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(OUT / "citanje_naslepo.pdf", {k: (v["group"], v["strips_from_page"], v["strips_in_image"]) for k, v in key.items()})


if __name__ == "__main__":
    main()
