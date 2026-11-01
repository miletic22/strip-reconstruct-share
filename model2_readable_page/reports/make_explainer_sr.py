"""One-page explainer (Serbian) of the Stage 1 -> Stage 2 pipeline on one simulated page.

Inputs: the mixed-pile outputs of run_pile_stage2.sh (model2_readable_page/out_pile_mixed/)
and runs/stage2/kill_dev. Output: model2_readable_page/out_show/objasnjenje_<page>.pdf (A4 landscape).

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with pymupdf \
      python model2_readable_page/reports/make_explainer_sr.py --page pi_cce5cf64_p1/p0
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
FONT, FONT_B = "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
RED = (0.80, 0.10, 0.10)


def jpg(img, q=88):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="pi_cce5cf64_p1/p0")
    a = ap.parse_args()
    P, safe = a.page, a.page.replace("/", "_")
    ds = ROOT / "runs/stage2/kill_dev"
    gt = json.loads((ds / "ground_truth.json").read_text()); prm = json.loads((ds / "generator_params.json").read_text())
    pdf = {Path(p).stem: ROOT / p for p in prm["pdfs"]}[P.split("/")[0]]
    sol = json.loads((ROOT / "runs/stage2/kill_dev_pages.json").read_text())
    pc = gt["pieces"]
    nxt = {x: y for v in gt["pages"].values() for x, y in zip(v["strip_ids"], v["strip_ids"][1:])}
    with pymupdf.open(pdf) as d:
        pix = d[0].get_pixmap(dpi=300)
        orig = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3][..., ::-1].copy()
    ids = [x for x in gt["pages"][P]["strip_ids"] if x]
    chain = max(sol["chains"], key=lambda c: sum(pc[x]["page_id"] == P for x in c))
    own = sum(pc[x]["page_id"] == P for x in chain)
    inked = [(x, y) for x, y in zip(chain, chain[1:]) if pc[x]["ink_fraction"] > .002 and pc[y]["ink_fraction"] > .002]
    right = sum(nxt.get(x) == y for x, y in inked)
    n_pile, n_pages = len(pc), len([k for k in gt["pages"] if "#" not in k])
    # pile excerpt: 16 strips of this page and 6 of others, shuffled
    others = [k for k in pc if pc[k]["page_id"] != P]
    random.seed(5); pile = list(ids); random.shuffle(pile)
    strips = [np.ascontiguousarray(np.rot90(cv2.imread(str(ds / "pieces" / f"{k}.jpg")), 1)) for k in pile]
    hh = max(s.shape[0] for s in strips)
    pile_img = np.hstack([np.pad(s, ((0, hh - s.shape[0]), (5, 5), (0, 0)), constant_values=245) for s in strips])
    M = ROOT / "model2_readable_page/out_pile_mixed"
    p1 = cv2.cvtColor(cv2.imread(str(M / "a4" / f"{safe}_compose.png"), 0), cv2.COLOR_GRAY2BGR)
    p2 = cv2.imread(str(M / "fill" / f"{safe}_filled_red.png"))

    # aligned close-up: a text-dense band of the Phase 2 page, found in the others at quarter resolution
    W0 = p2.shape[1]
    q1 = cv2.resize(p1, (W0, int(p1.shape[0] * W0 / p1.shape[1])), interpolation=cv2.INTER_AREA)
    rows = (cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY) < 128).mean(1)
    band = np.convolve(rows, np.ones(300) / 300, "same")
    yb = int(np.clip(np.argmax(band[400:-400]) + 400 - 150, 0, p2.shape[0] - 300))
    xa, xb = int(0.15 * W0), int(0.85 * W0)

    def small(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(255 - cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1.5)
    ref = small(p2[yb:yb + 300, xa:xb])

    def crop(img, w=1150, x0=150, h=300, y=None, dx=0):
        if y is None:
            m = cv2.matchTemplate(small(img), ref, cv2.TM_CCOEFF_NORMED); _, _, _, (x, yy) = cv2.minMaxLoc(m)
            y, dx = yy * 4, x * 4 - xa
        c = img[y:y + h, max(0, x0 + dx):max(0, x0 + dx) + w]
        return np.pad(c, ((0, h - c.shape[0]), (0, w - c.shape[1]), (0, 0)), constant_values=255)
    z = [crop(orig), crop(q1), crop(p2, y=yb)]

    doc = pymupdf.open()
    pg = doc.new_page(width=842, height=595)
    pg.insert_font(fontname="ar", fontfile=FONT); pg.insert_font(fontname="arb", fontfile=FONT_B)

    def text(x, y, s, size=9, bold=False, color=(0, 0, 0)):
        pg.insert_text((x, y), s, fontname="arb" if bold else "ar", fontsize=size, color=color)

    def box(rect, s, size=7.6, color=(0.15, 0.15, 0.15)):
        pg.insert_textbox(rect, s, fontname="ar", fontsize=size, color=color, lineheight=1.15)

    def image(rect, img):
        h, w = img.shape[:2]
        r = pymupdf.Rect(rect); s = min(r.width / w, r.height / h)
        cw, ch = w * s, h * s
        tgt = pymupdf.Rect(r.x0 + (r.width - cw) / 2, r.y0, r.x0 + (r.width + cw) / 2, r.y0 + ch)
        pg.insert_image(tgt, stream=jpg(img)); pg.draw_rect(tgt, color=(0.75, 0.75, 0.75), width=0.5)
        return tgt

    text(28, 34, "Kako od isečenih traka nastaje čitljiva strana", 17, True)
    text(28, 50, "Jedna strana javnog dokumenta (Odluka o auto-taksi prevozu, Grad Pirot), isečena na trake "
                 "široke 4 mm. Sečenje je simulirano na računaru.", 9, color=(0.3, 0.3, 0.3))
    cols = [("Original", "Za poređenje: strana pre sečenja. Model je ne vidi i ne koristi.", (0.45, 0.45, 0.45), ""),
            ("ULAZ: isečene trake", f"Ovo je sve što model dobija: {len(ids)} skenirane trake ove strane, "
                                    "izmešanog redosleda, na plavoj podlozi skenera.", (0.10, 0.30, 0.65), "ulaz"),
            ("Korak 1: spajanje traka", "Model nalazi redosled traka i poravnava ih po visini, gledajući samo "
                                        "ivice traka i mastilo na njima. Tekst se već čita, ali je isecan na svakom rezu.\n\n"
                                        "EdgeNet je konvoluciona neuronska mreža koja svaku ivicu trake pretvara u niz vektora (embeddings) "
                                        "duž cele trake. Poređenjem tih vektora za dve ivice dobija se verovatnoća da su trake bile "
                                        "susedne i vertikalni pomak između njih. Mreža je učena samonadgledano, kontrastivnim učenjem "
                                        "na virtuelno isečenim stranama, bez ručnog označavanja. Redosled se zatim traži kao problem "
                                        "trgovačkog putnika nad tim verovatnoćama. Na ovoj strani su svi spojevi između traka sa "
                                        f"tekstom tačni ({right} od {len(inked)}); u testu na izmešanoj gomili od 10.648 traka "
                                        "(193 strane) pronađeno je 93,6% takvih spojeva (95% CI: 91,9–95,2%).",
             (0, 0, 0), ""),
            ("IZLAZ: čitljiva strana", "Trake na pravoj širini A4 strane, ispravljeno istezanje papira, ublažene ivice "
                                       "rezova. Mastilo izgubljeno na rezu model dopisuje crvenom bojom.\n\n"
                                       "U-Net je konvoluciona mreža tipa enkoder–dekoder (oko 1,9 miliona parametara), učena na oko 550 "
                                       "simuliranih strana: ulaz su trake sa prazninama na rezovima i maska papira, a cilj je "
                                       "originalna strana. Mreža sme da menja samo uzan pojas oko svakog reza; sve ostalo ostaje "
                                       "originalni sken, a mastilo koje dopiše crta se crveno. Poravnanje na A4 i ispravka istezanja "
                                       "papira rade se klasičnom obradom slike, bez učenja. Na 23 test strane 92% crvenih piksela "
                                       "zaista odgovara mastilu iz originala (95% CI: 90–94%), a vraćeno je 77% mastila izgubljenog "
                                       "na rezovima (95% CI: 72–82%).", RED, "izlaz")]
    imgs = [orig, pile_img, p1, p2]
    x, wcol, top, himg = 28, 186, 62, 204
    for (title, desc, col, kind), img in zip(cols, imgs):
        text(x, top + 10, title, 10.5, True, col)
        r = image((x, top + 16, x + wcol, top + 16 + himg), img)
        if kind:
            pg.draw_rect(r, color=col, width=1.6)
        box(pymupdf.Rect(x, top + 22 + himg, x + wcol, top + 170 + himg), desc, 7.2)
        x += wcol + 10
    for xx in (28 + 2 * wcol + 11, 28 + 3 * wcol + 21):
        text(xx, top + 16 + himg / 2, "→", 13, True, (0.45, 0.45, 0.45))
    pg.draw_line((28 + wcol + 5, top + 2), (28 + wcol + 5, top + 168 + himg), color=(0.8, 0.8, 0.8), width=0.8)
    y = top + 176 + himg
    text(28, y, "Isti redovi teksta, uvećano", 10.5, True)
    labels = [("Original", (0, 0, 0)), ("Posle koraka 1", (0, 0, 0)), ("IZLAZ (crveno = dopisao model)", RED)]
    zx, zw = 28, 254
    for (lab, col), img in zip(labels, z):
        text(zx, y + 13, lab, 8.5, True, col)
        image((zx, y + 17, zx + zw, y + 17 + 62), img)
        zx += zw + 12
    y += 88
    pg.draw_rect(pymupdf.Rect(28, y, 814, y + 40), color=(0.85, 0.85, 0.85), fill=(0.97, 0.97, 0.97), width=0.5)
    box(pymupdf.Rect(36, y + 6, 808, y + 40),
        "Kako čitati izlaz: crno je uvek originalno mastilo sa skeniranih traka, samo pomereno ili posvetljeno, nikad "
        "precrtano. Crveno je procena modela o mastilu koje je nestalo na rezu: pomaže da se tekst pročita, ali nije "
        "dokaz. Brojeve napisane crvenim nikada ne treba uzimati kao pročitane.", 8.2)
    out = ROOT / f"model2_readable_page/out_show/objasnjenje_{safe}.pdf"
    doc.save(out, deflate=True)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
