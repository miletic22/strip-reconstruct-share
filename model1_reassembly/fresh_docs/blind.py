"""Blind heaps for the fresh-document test (docs/fresh_docs_test.md), and their scoring.

    # split one shredded setting into heaps the models see, and answer keys they never see
    uv run python model1_reassembly/fresh_docs/blind.py make <shredded_set> <fresh_root> <setting> [--heaps 4]
    # score Model 1 output of one heap against its answer key (after the run)
    uv run python model1_reassembly/fresh_docs/blind.py score <fresh_root> <setting> <heap>

<fresh_root>/input/<setting>/heap<k>/   manifest.json + pieces/<id>.jpg only: new random ids,
                                        files copied in random order (no order in names, manifest
                                        or file times); strips already turned at random (pile mode)
<fresh_root>/answers/<setting>/heap<k>/ ground_truth.json (new ids), feed_truth.json,
                                        generator_params.json, id_map.json (new id -> shredder id)
<fresh_root>/model1/<setting>/heap<k>/  solve_pile.py output (run later, by hand)
<fresh_root>/scores/<setting>/heap<k>.json

Each document's pages stay in one heap; documents are dealt to heaps by hash, so every heap
mixes publishers and both scripts. Scoring links the answer key next to a copy of the heap's
manifest and calls solve_pile.score on the solutions; the models never read answers/."""
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model1_reassembly/large_piles"))


def make(src: Path, root: Path, setting: str, heaps: int) -> None:
    g = json.loads((src / "ground_truth.json").read_text())
    man = json.loads((src / "manifest.json").read_text())
    files = {e["id"]: e["file"] for e in man["pieces"]}
    doc_of = lambda pid: g["pieces"][pid]["doc_id"].rsplit("_p", 1)[0]
    heap_of = lambda pid: int(hashlib.sha1(doc_of(pid).encode()).hexdigest(), 16) % heaps
    rng = random.Random(f"{setting}-blind")
    for k in range(heaps):
        inp, ans = root / "input" / setting / f"heap{k}", root / "answers" / setting / f"heap{k}"
        if (inp / "manifest.json").exists() and (ans / "ground_truth.json").exists():
            print(f"done already: {inp}", flush=True)
            continue
        shutil.rmtree(inp, ignore_errors=True)
        shutil.rmtree(ans, ignore_errors=True)
        (inp / "pieces").mkdir(parents=True)
        ans.mkdir(parents=True)
        old = [p for p in g["pieces"] if heap_of(p) == k]
        rng.shuffle(old)
        new = {}
        for pid in old:
            nid = "%012x" % rng.getrandbits(48)
            while nid in new:
                nid = "%012x" % rng.getrandbits(48)
            new[nid] = pid
            ext = Path(files[pid]).suffix
            shutil.copyfile(src / files[pid], inp / "pieces" / f"{nid}{ext}")     # random order
        back = {v: k_ for k_, v in new.items()}
        ids = sorted(new)
        m = dict(man, pieces=[{"id": i, "file": f"pieces/{i}{Path(files[new[i]]).suffix}"} for i in ids])
        (inp / "manifest.json").write_text(json.dumps(m, indent=1))
        pages = {}
        for pg, p in g["pages"].items():
            s = [back.get(x) if x is not None else None for x in p["strip_ids"]]
            if any(x is not None for x in s):
                pages[pg] = dict(p, strip_ids=s)
        gt = dict(g, pages=pages, pieces={back[pid]: dict(g["pieces"][pid], piece_id=back[pid]) for pid in old})
        (ans / "ground_truth.json").write_text(json.dumps(gt))
        (ans / "feed_truth.json").write_text(json.dumps({i: "normal" for i in ids}))
        (ans / "id_map.json").write_text(json.dumps(new))
        shutil.copyfile(src / "generator_params.json", ans / "generator_params.json")
        print(f"heap{k}: {len(ids)} strips, {len(pages)} pages, "
              f"{len({doc_of(p) for p in old})} documents -> {inp}", flush=True)


def score(root: Path, setting: str, heap: str) -> None:
    from solve_pile import score as score_parts
    inp, ans = root / "input" / setting / heap, root / "answers" / setting / heap
    out = root / "model1" / setting / heap
    view = root / "scores" / setting / f".{heap}_view"
    shutil.rmtree(view, ignore_errors=True)
    view.mkdir(parents=True)
    for f in ("manifest.json", "pieces"):
        os.symlink((inp / f).resolve(), view / f)
    for f in ("ground_truth.json", "feed_truth.json"):
        os.symlink((ans / f).resolve(), view / f)
    results = {kind: out / f"{heap}_{kind}.json" for kind in ("normal", "sideways") if (out / f"{heap}_{kind}.json").exists()}
    res = {"setting": setting, "heap": heap, "route": json.loads((out / "result.json").read_text()).get("feed"),
           "combined": score_parts(view, results)}
    dest = root / "scores" / setting / f"{heap}.json"
    dest.write_text(json.dumps(res, indent=1))
    shutil.rmtree(view)
    print(json.dumps(res["combined"], indent=1))


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "make":
        heaps = int(sys.argv[sys.argv.index("--heaps") + 1]) if "--heaps" in sys.argv else 4
        make(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], heaps)
    elif cmd == "score":
        score(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
