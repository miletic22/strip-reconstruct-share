"""A mixed-feed pile: some pages fed normally, the rest sideways, all strips in one heap.

    uv run python model1_reassembly/large_piles/make_pile_mixed.py [out]
    uv run python model1_reassembly/large_piles/make_pile_mixed.py data/sr_pile_mixed_v2 --v2

Built from the two existing test piles of the same 193 held-out pages: data/sr_pile10k
(normal feed, original simulator) and data/sr_pile_sideways (sideways, edge-calibrated
simulator). Each page is taken from one of them, chosen by a hash of its name (about half
each), so every page appears once. Strips are linked, not copied. The two halves come from
different simulator settings (tear line), as the two piles do; with --v2 the normal half comes
from data/sr_pile_normal_v2, so both halves share the edge-calibrated simulator.

    ... make_pile_mixed.py data/sr_pile_mixed_s06 --normal data/sr_pile_normal_s06 --sideways data/sr_pile_sideways_s06

--normal/--sideways: take the halves from these piles instead (same pages, same split)."""
import hashlib
import json
import os
import sys
from pathlib import Path

NORMAL, SIDEWAYS = Path("data/sr_pile10k"), Path("data/sr_pile_sideways")
if "--v2" in sys.argv:                      # both halves under the edge-calibrated simulator
    NORMAL = Path("data/sr_pile_normal_v2")
    sys.argv.remove("--v2")
for flag in ("--normal", "--sideways"):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if flag == "--normal":
            NORMAL = Path(sys.argv[i + 1])
        else:
            SIDEWAYS = Path(sys.argv[i + 1])
        del sys.argv[i:i + 2]


def sideways(page_id: str) -> bool:
    return hashlib.sha1(page_id.encode()).digest()[0] % 2 == 1


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sr_pile_mixed")
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    pieces, pages, missing, feed = {}, {}, [], {}
    man = []
    for src, want in ((NORMAL, False), (SIDEWAYS, True)):
        g = json.loads((src / "ground_truth.json").read_text())
        m = {e["id"]: e for e in json.loads((src / "manifest.json").read_text())["pieces"]}
        keep = {pid for pid in g["pages"] if sideways(pid) == want}
        pages.update({pid: g["pages"][pid] for pid in keep})
        missing += [x for x in g.get("missing", []) if x["page_id"] in keep]
        for k, v in g["pieces"].items():
            if v["page_id"] not in keep:
                continue
            assert k not in pieces
            pieces[k] = v
            feed[k] = "sideways" if want else "normal"
            f = m[k]["file"]
            dst = out / f
            if not dst.exists():
                os.symlink(os.path.relpath((src / f).resolve(), dst.parent.resolve()), dst)   # relative: the pile moves with the repo
            man.append({"id": k, "file": f})
    meta = json.loads((NORMAL / "manifest.json").read_text())
    meta["pieces"] = sorted(man, key=lambda e: e["id"])
    meta["scenario"]["cut_direction"] = "mixed"
    (out / "manifest.json").write_text(json.dumps(meta))
    g = json.loads((NORMAL / "ground_truth.json").read_text())
    g.update(pieces=pieces, pages=pages, missing=missing, segments={})
    (out / "ground_truth.json").write_text(json.dumps(g))
    (out / "feed_truth.json").write_text(json.dumps(feed))
    n_side = sum(v == "sideways" for v in feed.values())
    print(f"{len(pages)} pages, {len(pieces)} strips ({n_side} sideways) -> {out}")


if __name__ == "__main__":
    main()
