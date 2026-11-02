"""The sideways pages of an EdgeNet cache, as a cache of their own (relative links, no copies).

    uv run python model1_reassembly/sideways_feed/sideways_only_cache.py <cache> <out>

<cache> is a strip.deep.bands cache built with --sideways; <out>/index.json lists the entries
marked "sideways", in the same order and under the same file names, each file a link to
../<cache name>/<file>. This is how runs/deep/cache/sr_sideways_only relates to sr_sideways
(TRAINING.md section 3), whose own filtering command was not recorded."""
import json
import os
import sys
from pathlib import Path


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    assert not out.exists(), f"{out} exists"
    tmp = out.with_name(f".partial_{out.name}")
    tmp.mkdir(parents=True)
    keep = [e for e in json.loads((src / "index.json").read_text()) if e.get("sideways")]
    for e in keep:
        os.symlink(f"../{src.name}/{e['file']}", tmp / e["file"])
    (tmp / "index.json").write_text(json.dumps(keep, indent=0))
    tmp.rename(out)
    print(f"{len(keep)} sideways pages of {src} -> {out}")


if __name__ == "__main__":
    main()
