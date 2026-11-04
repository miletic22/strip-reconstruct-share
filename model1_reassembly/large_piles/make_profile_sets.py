"""Sets shredded with drawn shredder profiles (model1_reassembly/docs/robustness_plan.md, Phase 1).

A profile is one shredder and scanner: every knob in strip.shredder.SPREAD_KEYS is the base
setting times a factor drawn log-uniformly in [1/R, R] (R = PROFILE_R = 2). The pages of one
case share the profile, and each page varies around it by PROFILE_SPREAD (param_spread 0.1).
Base settings: sideways_sets_v2.params (the 4 mm test settings with the tear line tuned to real
D2/D3 edges), as every v2 pile. Strip width stays 4 mm. Each shredded set stores its profile
(factors and R) in generator_params.json; a set merged from several gets the list of its parts.

    uv run python model1_reassembly/large_piles/make_profile_sets.py range <out_root> [--n 16] [--seed 2000]
        16 training-side pages (those of tune_tear.py), normal feed, one set per profile: the two
        corners (all knobs at 1/R, all at R) and --n random profiles -> <out_root>/<name>
    uv run python model1_reassembly/large_piles/make_profile_sets.py range-stats <out_root> <out.json>
        contour_stats.py on those sets and on D1-D3 (the range check)
    uv run python model1_reassembly/large_piles/make_profile_sets.py train normal|sideways <out_root> <case> [--seed N]
        one training case (CASES cases of PAGES pages per feed) of training-side pages (documents
        outside the held-out split) -> <out_root>/c<case>; tables included
    uv run python model1_reassembly/large_piles/make_profile_sets.py pool <out> <set> [<set> ...]
        several sets in one heap (pieces linked, not copied): a multi-shredder set
    uv run python model1_reassembly/large_piles/make_profile_sets.py dev <name> <out_root>
        one dev pile of DEV (pages of held-out validation documents only) -> <out_root>/<name>
    uv run python model1_reassembly/large_piles/make_profile_sets.py test <name> <out_root>
    uv run python model1_reassembly/large_piles/make_profile_sets.py testc <name> <out_root>
    uv run python model1_reassembly/large_piles/make_profile_sets.py profiles <out.json>
        Phase 4 only, after the freeze: a test pile of TEST (the 193 held-out test pages), a
        sideways test C set of TEST_C; profiles writes every test profile without shredding

    uv run python model1_reassembly/large_piles/make_profile_sets.py fresh <setting> <pdf_dir> <out_root>
        the fresh-document test: every page of <pdf_dir> under one FRESH setting (pile mode)

Every pile keeps blank strips and turns half the strips upside down, as the test piles. A set is
written to .partial_<name> and renamed when complete; an existing output is never written over,
so a job that tools/run_pool.py stopped can simply be started again."""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import pymupdf
from sideways_sets_v2 import params  # noqa: E402

from strip.datasets.sr_gov import judge, page_stats, raw_name, table_like, text_key
from strip.shredder import PROFILE_R, PROFILE_SPREAD, SPREAD_KEYS, apply_profile, draw_profile, shred

RAW = Path("data/external/sr_gov/raw")
TRAIN = Path("data/sr_gov_pdfs/train")
CASES, PAGES = 24, 20                       # training cases per feed, pages per case
DEV_PAGES, DEV_PER_DOC = 193, 40            # dev pile size (as the test piles), cap per document
# dev piles: feed, number of profiles, seed (profiles and page draw); "mixed": one profile, both feeds
DEV = {
    "dev_n1": ("normal", 1, 7101), "dev_n2": ("normal", 1, 7102), "dev_n3": ("normal", 1, 7103),
    "dev_s1": ("sideways", 1, 7111), "dev_s2": ("sideways", 1, 7112), "dev_s3": ("sideways", 1, 7113),
    "dev_nmulti": ("normal", 3, 7121), "dev_smulti": ("sideways", 3, 7122),
    "dev_mixed": ("mixed", 1, 7131),
}
TRAIN_SEED = {"normal": 7001, "sideways": 7002}
# Phase 4 test piles (robustness_frozen.md): the 193 held-out test pages of data/sr_pile10k_pdfs,
# shredded anew; feed, profile kinds (see profile()), seed
TEST_PAGES = Path("data/sr_pile10k_pdfs")
TEST = {
    "test_n1": ("normal", ["low"], 8101), "test_n2": ("normal", ["random"], 8102),
    "test_n3": ("normal", ["random"], 8103), "test_n4": ("normal", ["random"], 8104),
    "test_s1": ("sideways", ["high"], 8111), "test_s2": ("sideways", ["tuned"], 8112),
    "test_s3": ("sideways", ["random"], 8113), "test_s4": ("sideways", ["random"], 8114),
    "test_nmulti": ("normal", ["random"] * 3, 8121), "test_smulti": ("sideways", ["random"] * 3, 8122),
    "test_mixed": ("mixed", ["random"], 8131),
}
# sideways test C (the same 105 pages as runs/deep/sr_testC_sideways_v2, its settings otherwise)
TEST_C = {"testC_r1": ("random", 8201), "testC_r2": ("random", 8202)}


def doc(name: str) -> str:
    return name.rsplit("_p", 1)[0]


def held_out(d: str) -> bool:
    """The held-out (validation) documents of every Model 1 and Model 2 training run."""
    return int(hashlib.sha1(d.encode()).hexdigest(), 16) % 1000 / 1000 < 0.12


def turned(srcs: list[Path], pdf_dir: Path, deg: int) -> list[Path]:
    """Copies of single-page PDFs turned by deg (sideways feed: 90), written once."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for src in srcs:
        dst = pdf_dir / src.name
        if not dst.exists():
            d = pymupdf.open(src)
            for page in d:
                page.set_rotation((page.rotation + deg) % 360)
            d.save(dst)
        out.append(dst)
    return out


def shred_profile(pdfs: list[Path], out: Path, seed: int, factors: dict, workers: int = 4,
                  pile: bool = True, extra: dict | None = None) -> None:
    if out.exists():                     # finished: sets are renamed into place only when complete
        print(f"done already: {out}", flush=True)
        return
    final, out = out, out.with_name(f".partial_{out.name}")
    shutil.rmtree(out, ignore_errors=True)   # a job stopped by tools/run_pool.py and started again
    p = apply_profile(params(seed), factors)
    if pile:
        p.flip_prob, p.drop_blank = 0.5, False
    gt = shred(pdfs, out, p, workers, "none")
    g = json.loads((out / "generator_params.json").read_text())
    g["profile"] = {"r": PROFILE_R, "spread": PROFILE_SPREAD, "factors": factors, **(extra or {})}
    (out / "generator_params.json").write_text(json.dumps(g, indent=1))
    if (extra or {}).get("feed"):
        (out / "feed_truth.json").write_text(json.dumps({k: extra["feed"] for k in gt.pieces}))
    out.rename(final)
    print(f"{len(pdfs)} pages -> {len(gt.pieces)} pieces in {final}", flush=True)


def pool(out: Path, srcs: list[Path], feeds: list[str] | None = None) -> None:
    """Merge sets into one heap; pieces are relative links. feeds: each set's feed, for
    feed_truth.json (a mixed pile)."""
    if out.exists():
        print(f"done already: {out}", flush=True)
        return
    final, out = out, out.with_name(f".partial_{out.name}")
    shutil.rmtree(out, ignore_errors=True)
    (out / "pieces").mkdir(parents=True)
    pieces, pages, missing, feed, man, parts = {}, {}, [], {}, [], []
    for n, src in enumerate(srcs):
        g = json.loads((src / "ground_truth.json").read_text())
        m = {e["id"]: e for e in json.loads((src / "manifest.json").read_text())["pieces"]}
        ft = json.loads((src / "feed_truth.json").read_text()) if (src / "feed_truth.json").exists() else None
        for pid in g["pages"]:
            assert pid not in pages, f"page {pid} in two parts"
        pages.update(g["pages"])
        missing += g.get("missing", [])
        for k, v in g["pieces"].items():
            assert k not in pieces
            pieces[k] = v
            if feeds:
                feed[k] = feeds[n]
            elif ft is not None:
                feed[k] = ft[k]
            dst = out / m[k]["file"]
            os.symlink(os.path.relpath((src / m[k]["file"]).resolve(), dst.parent.resolve()), dst)
            man.append({"id": k, "file": m[k]["file"]})
        gp = json.loads((src / "generator_params.json").read_text())
        parts.append({"set": str(src), "pages": len(g["pages"]), "seed": gp["seed"], "profile": gp.get("profile"),
                      **({"feed": feeds[n]} if feeds else {})})
    meta = json.loads((srcs[0] / "manifest.json").read_text())
    meta["pieces"] = sorted(man, key=lambda e: e["id"])
    if feeds and len(set(feeds)) > 1:
        meta["scenario"]["cut_direction"] = "mixed"
    (out / "manifest.json").write_text(json.dumps(meta))
    g = json.loads((srcs[0] / "ground_truth.json").read_text())
    g.update(pieces=pieces, pages=pages, missing=missing, segments={})
    (out / "ground_truth.json").write_text(json.dumps(g))
    if feed:
        (out / "feed_truth.json").write_text(json.dumps(feed))
    (out / "generator_params.json").write_text(json.dumps({"generator": "make_profile_sets.pool", "parts": parts}, indent=1))
    out.rename(final)                    # links are relative and the folder depth is unchanged
    print(f"{len(pages)} pages, {len(pieces)} strips from {len(srcs)} sets -> {final}", flush=True)


def training_pages(feed: str) -> list[list[Path]]:
    """CASES lists of PAGES training-side pages; each page about once per feed."""
    pdfs = [f for f in sorted(TRAIN.glob("*.pdf")) if not held_out(doc(f.stem))]
    random.Random(TRAIN_SEED[feed]).shuffle(pdfs)
    return [[pdfs[(c * PAGES + i) % len(pdfs)] for i in range(PAGES)] for c in range(CASES)]


def dev_pool(pdf_dir: Path) -> list[Path]:
    """Text pages (sr_gov.judge, no tables) of the held-out validation documents, at most
    DEV_PER_DOC per document, none repeating the text of a training-side page or of another
    chosen page; written once as single-page PDFs <doc>_p<N>.pdf."""
    rows = list(csv.DictReader(open("data/sr_gov_pdfs/sources.csv")))
    train_keys = {text_key(pymupdf.open(RAW / raw_name(r["source_url"]))[int(r["page"]) - 1].get_text())
                  for r in rows if r["split"] == "train" and not held_out(doc(r["file"]))
                  and (RAW / raw_name(r["source_url"])).exists()}
    docs = sorted({(r["source_url"], doc(r["file"])) for r in rows if r["split"] == "train" and held_out(doc(r["file"]))})
    cands = defaultdict(list)
    for url, stem in docs:
        path = RAW / raw_name(url)
        if path.exists():
            for i, page in enumerate(pymupdf.open(path)):
                s = page_stats(page)
                if judge(s)[0] and not table_like(s):
                    cands[stem].append((path, i))
    rng, chosen, seen = random.Random(71), [], set(train_keys)
    for stem in sorted(cands):
        pages = cands[stem][:]
        rng.shuffle(pages)
        kept = 0
        for path, i in pages:
            key = text_key(pymupdf.open(path)[i].get_text())
            if key in seen or kept >= DEV_PER_DOC:
                continue
            seen.add(key)
            chosen.append((stem, path, i))
            kept += 1
    pdf_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, path, i in chosen:
        f = pdf_dir / f"{stem}_p{i + 1}.pdf"
        if not f.exists():
            single = pymupdf.open()
            single.insert_pdf(pymupdf.open(path), from_page=i, to_page=i)
            single.save(f)
        files.append(f)
    return files


def profile(rng: np.random.Generator, kind: str) -> dict[str, float]:
    """random: drawn from the range; low / high: the corners; tuned: the base itself (the tear
    line tuned to real D2/D3 edges, every factor 1)."""
    if kind == "random":
        return draw_profile(rng)
    if kind == "tuned":
        return {k: 1.0 for k in SPREAD_KEYS}
    return draw_profile(rng, corner=kind)


def build_pile(name: str, feed: str, kinds: list[str], seed: int, rng: np.random.Generator, pages: list[Path],
               root: Path, side_dir: Path) -> None:
    """One pile: feed normal / sideways / mixed (one profile, pages split by sideways_page);
    one profile per entry of kinds (several: each page from one of them, a multi-shredder pile)."""
    if feed == "mixed":
        f = profile(rng, kinds[0])
        side = [p for p in pages if sideways_page(p.stem)]
        parts = [(root / f"{name}_parts/normal", [p for p in pages if p not in side], "normal"),
                 (root / f"{name}_parts/sideways", turned(side, side_dir, 90), "sideways")]
        for i, (out, pdfs, fd) in enumerate(parts):
            shred_profile(pdfs, out, seed * 10 + i, f, 4, extra={"pile": name, "feed": fd, "kind": kinds[0]})
        pool(root / name, [o for o, _, _ in parts], [fd for *_, fd in parts])
        return
    if feed == "sideways":
        pages = turned(pages, side_dir, 90)
    if len(kinds) == 1:
        shred_profile(pages, root / name, seed, profile(rng, kinds[0]), 4,
                      extra={"pile": name, "feed": feed, "kind": kinds[0]})
        return
    who = rng.integers(len(kinds), size=len(pages))
    outs = []
    for j, kind in enumerate(kinds):
        out = root / f"{name}_parts/p{j}"
        shred_profile([p for p, w in zip(pages, who) if w == j], out, seed * 10 + j, profile(rng, kind), 4,
                      extra={"pile": name, "feed": feed, "part": j, "kind": kind})
        outs.append(out)
    pool(root / name, outs)


def sideways_page(name: str) -> bool:
    return hashlib.sha1(name.encode()).digest()[0] % 2 == 1          # as make_pile_mixed.py


def main() -> None:
    cmd, opt = sys.argv[1], lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == "range":
        root = Path(sys.argv[2])
        pdfs = sorted(TRAIN.glob("*.pdf"))[::32][:16]                   # tune_tear.py's pages
        rng = np.random.default_rng(int(opt("--seed", 2000)))
        profs = {"low": draw_profile(rng, corner="low"), "high": draw_profile(rng, corner="high")}
        profs |= {f"r{i:02d}": draw_profile(rng) for i in range(int(opt("--n", 16)))}
        for name, f in profs.items():
            shred_profile(pdfs, root / name, 5, f, 8, pile=False, extra={"name": name})
    elif cmd == "range-tear":
        # the shared tear line alone widened to x/÷ 3 (the knob behind contour top-1), as a check
        # of whether a wider R could reach D3's contour top-1; <out_root>/<name>, stats to <out.json>
        from contour_stats import stats
        root, out = Path(sys.argv[2]), Path(sys.argv[3])
        pdfs = sorted(TRAIN.glob("*.pdf"))[::32][:16]
        smooth = ("fray_mid_px", "fray_hf_px", "fray_loss_px")
        sets = {"tear3": {k: 3.0 if k == "fray_shared_px" else 1.0 for k in SPREAD_KEYS},
                "tear3_smooth": {k: 3.0 if k == "fray_shared_px" else 1 / 3 if k in smooth else 1.0 for k in SPREAD_KEYS}}
        res = {}
        for name, f in sets.items():
            shred_profile(pdfs, root / name, 5, f, 8, pile=False, extra={"name": name})
            res[name] = {**stats(root / name, None), "profile": f}
            print(name, json.dumps({k: v for k, v in res[name].items() if k != "profile"}), flush=True)
        out.write_text(json.dumps(res, indent=1))
    elif cmd == "range-stats":
        from contour_stats import stats
        root, out = Path(sys.argv[2]), Path(sys.argv[3])
        sets = {"D1": Path("data/s_marques"), "D2": Path("data/s_isri_ocr"), "D3": Path("data/s_cdip")}
        sets |= {d.name: d for d in sorted(root.iterdir()) if (d / "ground_truth.json").exists()}
        res = {}
        for name, ds in sets.items():
            res[name] = stats(ds, None)
            if (ds / "generator_params.json").exists():
                res[name]["profile"] = json.loads((ds / "generator_params.json").read_text())["profile"]["factors"]
            print(name, json.dumps({k: v for k, v in res[name].items() if k != "profile"}), flush=True)
        out.write_text(json.dumps(res, indent=1))
    elif cmd == "train":
        feed, root, case = sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
        seed = int(opt("--seed", TRAIN_SEED[feed] * 100 + case))
        srcs = training_pages(feed)[case]
        pdfs = turned(srcs, root / "_pdfs", 90) if feed == "sideways" else srcs
        f = draw_profile(np.random.default_rng(seed))
        shred_profile(pdfs, root / f"c{case:02d}", seed, f, 4, extra={"case": case, "feed": feed})
    elif cmd == "pool":
        pool(Path(sys.argv[2]), [Path(x) for x in sys.argv[3:]])
    elif cmd == "dev":
        name, root = sys.argv[2], Path(sys.argv[3])
        feed, n_prof, seed = DEV[name]
        pages = dev_pool(root / "dev_pages_pdfs")
        rng = np.random.default_rng(seed)
        pick = sorted(rng.choice(len(pages), size=min(DEV_PAGES, len(pages)), replace=False))
        build_pile(name, feed, ["random"] * n_prof, seed, rng, [pages[i] for i in pick], root, root / "dev_pages_sideways_pdfs")
    elif cmd == "test":
        name, root = sys.argv[2], Path(sys.argv[3])
        feed, kinds, seed = TEST[name]
        build_pile(name, feed, kinds, seed, np.random.default_rng(seed), sorted(TEST_PAGES.glob("*.pdf")), root,
                   root / "test_pages_sideways_pdfs")
    elif cmd == "testc":
        name, root = sys.argv[2], Path(sys.argv[3])
        kind, seed = TEST_C[name]
        v2 = json.loads(Path("runs/deep/sr_testC_sideways_v2/generator_params.json").read_text())["pdfs"]
        pdfs = turned([Path("data/sr_testC_pdfs") / Path(f).name for f in v2], root / "testC_pages_sideways_pdfs", 90)
        shred_profile(pdfs, root / name, seed, profile(np.random.default_rng(seed), kind), 8, pile=False,
                      extra={"set": name, "feed": "sideways", "kind": kind})
    elif cmd == "profiles":
        # the profile factors of every test set, drawn from the seeds without shredding (for the freeze)
        out = {}
        for name, (feed, kinds, seed) in TEST.items():
            rng = np.random.default_rng(seed)
            if feed != "mixed" and len(kinds) > 1:
                rng.integers(len(kinds), size=len(sorted(TEST_PAGES.glob("*.pdf"))))
            out[name] = {"feed": feed, "seed": seed, "profiles": [{"kind": k, "factors": profile(rng, k)} for k in kinds]}
        for name, (kind, seed) in TEST_C.items():
            out[name] = {"feed": "sideways", "seed": seed,
                         "profiles": [{"kind": kind, "factors": profile(np.random.default_rng(seed), kind)}]}
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    elif cmd == "fresh":
        # fresh documents (fresh_docs/collect.py): every page under each FRESH setting, pile mode
        # (half the strips turned, blanks kept), the same pages in every set -> <out_root>/fresh_<name>
        name, pdf_dir, root = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
        k = list(FRESH).index(name)
        shred_profile(sorted(pdf_dir.glob("*.pdf")), root / f"fresh_{name}", 9001 + k, fresh_factors(name),
                      int(opt("--workers", 6)), pile=True, extra={"set": f"fresh_{name}"})
    else:
        raise SystemExit(__doc__)


# fresh-document test (docs/fresh_docs_test.md): the corners, the tuned base, and the six profiles
# of the held-out dev piles (dev_n1-n3 and the three parts of dev_nmulti)
FRESH = {"low": None, "tuned": None, "high": None, "n1": "dev_n1", "n2": "dev_n2", "n3": "dev_n3",
         "m0": "dev_nmulti_parts/p0", "m1": "dev_nmulti_parts/p1", "m2": "dev_nmulti_parts/p2"}


def fresh_factors(name: str) -> dict[str, float]:
    if FRESH[name] is None:
        return {k: {"low": 1 / PROFILE_R, "tuned": 1.0, "high": PROFILE_R}[name] for k in SPREAD_KEYS}
    return json.loads((Path("data/sr_robust") / FRESH[name] / "generator_params.json").read_text())["profile"]["factors"]


if __name__ == "__main__":
    main()
