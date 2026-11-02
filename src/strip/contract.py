"""Data contract shared by the generator, solvers and the evaluation harness.

A dataset directory looks like:

    <dataset>/
      manifest.json        what a solver may read: piece ids, image files, generator params
      pieces/<id>.jpg      one scan per piece, piece on a blue backing, skewed, noisy
      ground_truth.json    what only the evaluator may read

manifest.json's "scenario" may say "flips_possible": false when no piece can be
turned 180° (simulated sets); when it is missing, flips are assumed possible.

A solver writes a solution.json:

    {
      "chains":  [["id", "id", ...], ...],   # each chain is top-to-bottom order
      "flipped": ["id", ...],                # optional: pieces the solver rotated 180°
      "joins":   [["a", "b", 0.93], ...],    # optional: confidence that b directly follows a
      "provenance": {...}                    # optional: what produced it (see provenance())
    }

Every piece in the manifest must appear in exactly one chain. Pages may be
concatenated within one chain; the harness only scores adjacency and order.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

CONTRACT_VERSION = 1


@dataclass
class PieceTruth:
    piece_id: str
    doc_id: str
    page_id: str            # "<doc_id>/p<page_index>"
    strip_index: int        # 0 = top strip of the page
    n_strips: int           # strips the page was cut into, missing ones included
    flipped: bool           # scanned upside down
    skew_deg: float
    y_top: float            # mean cut position in page pixels
    y_bottom: float
    top_edge: str           # "text" | "between_lines" | "blank" | "page_edge"
    bottom_edge: str
    ink_fraction: float


@dataclass
class PageTruth:
    page_id: str
    doc_id: str
    text: str
    height_px: int
    width_px: int
    strip_ids: list[str | None]   # top-to-bottom; None where the piece was dropped


@dataclass
class GroundTruth:
    version: int
    pieces: dict[str, PieceTruth]
    pages: dict[str, PageTruth]
    missing: list[dict] = field(default_factory=list)

    def save(self, path: Path) -> None:
        data = {
            "version": self.version,
            "pieces": {k: asdict(v) for k, v in self.pieces.items()},
            "pages": {k: asdict(v) for k, v in self.pages.items()},
            "missing": self.missing,
        }
        path.write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: Path) -> "GroundTruth":
        data = json.loads(Path(path).read_text())
        return cls(
            version=data["version"],
            pieces={k: PieceTruth(**v) for k, v in data["pieces"].items()},
            pages={k: PageTruth(**v) for k, v in data["pages"].items()},
            missing=data.get("missing", []),
        )


@dataclass
class Solution:
    chains: list[list[str]]
    flipped: list[str] = field(default_factory=list)
    joins: list[tuple[str, str, float]] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        if not data["provenance"]:
            del data["provenance"]
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Solution":
        data = json.loads(Path(path).read_text())
        return cls(
            chains=data["chains"],
            flipped=data.get("flipped", []),
            joins=[tuple(j) for j in data.get("joins", [])],
            provenance=data.get("provenance", {}),
        )


@lru_cache(maxsize=1)
def git_commit() -> dict:
    """The checkout's commit, and whether tracked files differ from it; None outside git."""
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip() != ""
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": head, "dirty": dirty}


def provenance(confidence: str, settings=None, models: dict | None = None, args: list[str] | None = None) -> dict:
    """What produced a solution: the kind of its join confidence (sinkhorn, margin, mcmc,
    margin_platt), the solver Settings, the model files used as {role: {"path", "sha256"}}
    (strip.weights.record), the command-line arguments and the git commit. `confidence` is what
    the joins' numbers are; it differs from settings.confidence when they were mapped afterwards
    (run_pile.py with a join calibration: margin_platt)."""
    out = {"confidence": confidence}
    if settings is not None:
        out["settings"] = asdict(settings)
    if models is not None:
        out["models"] = models
    if args is not None:
        out["args"] = [str(a) for a in args]
    out["git"] = git_commit()
    return out


def load_manifest(dataset: Path) -> dict:
    return json.loads((Path(dataset) / "manifest.json").read_text())


def allows_flips(manifest: dict) -> bool:
    """scenario.flips_possible; True when missing (a strip of real material can be turned)."""
    return bool(manifest.get("scenario", {}).get("flips_possible", True))
