"""Check or rewrite models/SHA256SUMS, which strip.weights checks every weight file against.

    uv run python tools/weights_sums.py           # exit 1 if a file under models/ is missing,
                                                  # unlisted or changed
    uv run python tools/weights_sums.py --write   # list every file under models/ afresh

Same format as `shasum -a 256 models/...`, so `shasum -a 256 -c models/SHA256SUMS` from the
repo root checks it too.
"""
from __future__ import annotations

import sys

from strip.weights import ROOT, SUMS, read_sums, sha256


def files() -> list:
    return sorted(p for p in (ROOT / "models").rglob("*") if p.is_file() and p != SUMS and p.name != ".DS_Store")


def main() -> int:
    if "--write" in sys.argv[1:]:
        SUMS.write_text("".join(f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files()))
        print(f"wrote {SUMS.relative_to(ROOT)} ({len(files())} files)")
        return 0
    listed, bad = read_sums(), []
    for p in files():
        if p.resolve() not in listed:
            bad.append(f"not listed: {p.relative_to(ROOT)}")
        elif sha256(p) != listed[p.resolve()]:
            bad.append(f"changed:    {p.relative_to(ROOT)}")
    bad += [f"missing:    {p.relative_to(ROOT)}" for p in listed if not p.exists()]
    print("\n".join(bad) or f"{len(listed)} weight files match {SUMS.relative_to(ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
