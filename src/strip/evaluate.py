"""Score a solution against ground truth.

Metrics (all in [0, 1], higher is better):
  neighbor_accuracy    share of true adjacent pairs (a directly above b, skipping
                       dropped pieces) that the solution joins in that order.
                       The standard metric in the strip-shredding literature.
  strict_neighbor_acc  same, but both pieces must also have the right orientation
  join_precision       share of the solution's joins that are true pairs; joins
                       from the last strip of one page to the first of another
                       are neutral and left out
  perfect_page_rate    pages whose strips appear as one contiguous, ordered run
  order_accuracy       for same-page pieces placed in one chain, share of pairs
                       in the right relative order
  page_ari / doc_ari   adjusted Rand index of chains against pages / documents
  flip_accuracy        share of pieces whose orientation the solution got right
  literature_accuracy  the papers' metric, for comparison with published numbers

Also reported: neighbor accuracy by cut type (text / between_lines / blank /
gap), and, if the solution gives join confidences, accuracy per confidence bin.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from .contract import GroundTruth, Solution, load_manifest


class InvalidSolution(ValueError):
    pass


def validate(sol: Solution, piece_ids: set[str]) -> None:
    seen = Counter(pid for chain in sol.chains for pid in chain)
    dupes = [p for p, c in seen.items() if c > 1]
    unknown = set(seen) - piece_ids
    absent = piece_ids - set(seen)
    if dupes or unknown or absent:
        raise InvalidSolution(f"{len(dupes)} duplicated, {len(unknown)} unknown, "
                              f"{len(absent)} missing piece ids")


def true_pairs(gt: GroundTruth) -> dict[tuple[str, str], str]:
    """Adjacent present pairs per page -> kind of cut between them ("gap" if a piece was dropped)."""
    pairs = {}
    for page in gt.pages.values():
        prev, gap = None, False
        for pid in page.strip_ids:
            if pid is None:
                gap = prev is not None
                continue
            if prev is not None:
                pairs[(prev, pid)] = "gap" if gap else gt.pieces[prev].bottom_edge
            prev, gap = pid, False
    return pairs


def literature_accuracy(sol: Solution, pairs, page_first, page_last) -> float:
    """The neighbour-comparison accuracy of the strip-shredding papers (Marques &
    Freitas; Paixão et al.): chains are concatenated into one sequence of n
    pieces, and of its n - 1 adjacencies the share that are right, where the
    last strip of any page followed by the first strip of any page is right.
    Not comparable to neighbor_accuracy, which divides by true pairs only."""
    seq = [pid for chain in sol.chains for pid in chain]
    if len(seq) < 2:
        return 1.0
    ok = sum((a, b) in pairs or (a in page_last and b in page_first) for a, b in zip(seq, seq[1:]))
    return ok / (len(seq) - 1)


def ari(labels_a: list, labels_b: list) -> float:
    n = len(labels_a)
    if n < 2:
        return 1.0
    cont = Counter(zip(labels_a, labels_b))
    sum_ij = sum(comb(v, 2) for v in cont.values())
    sum_a = sum(comb(v, 2) for v in Counter(labels_a).values())
    sum_b = sum(comb(v, 2) for v in Counter(labels_b).values())
    expected = sum_a * sum_b / comb(n, 2)
    denom = 0.5 * (sum_a + sum_b) - expected
    return 1.0 if denom == 0 else (sum_ij - expected) / denom


def evaluate(gt: GroundTruth, sol: Solution, piece_ids: set[str] | None = None) -> dict:
    validate(sol, set(gt.pieces) if piece_ids is None else piece_ids)
    pairs = true_pairs(gt)
    flipped = set(sol.flipped)
    orient_ok = {pid: (pid in flipped) == t.flipped for pid, t in gt.pieces.items()}

    # A chain read upside down is the same reconstruction: b above a with both
    # pieces wrongly oriented is the contact a above b seen turned 180°. Joins are
    # put in canonical (upright) form before scoring; the strict metric still
    # requires the solver's orientations to be right.
    def canonical(a, b):
        return (b, a) if not orient_ok[a] and not orient_ok[b] else (a, b)

    joins = [canonical(a, b) for chain in sol.chains for a, b in zip(chain, chain[1:])]
    join_set = set(joins)
    upright_chains = [chain[::-1] if sum(not orient_ok[p] for p in chain) * 2 > len(chain) else chain
                      for chain in sol.chains]

    page_first, page_last = {}, {}
    for page in gt.pages.values():
        present = [p for p in page.strip_ids if p is not None]
        if present:
            page_first[present[0]] = page.page_id
            page_last[present[-1]] = page.page_id

    hit = [p for p in pairs if p in join_set]
    strict = [p for p in hit if orient_ok[p[0]] and orient_ok[p[1]]]
    neutral = [(a, b) for a, b in joins if (a, b) not in pairs and a in page_last and b in page_first]
    scored_joins = len(joins) - len(neutral)

    by_kind_total, by_kind_hit = Counter(pairs.values()), Counter(pairs[p] for p in hit)

    position = {}
    for ci, chain in enumerate(upright_chains):
        for i, pid in enumerate(chain):
            position[pid] = (ci, i)

    perfect, order_ok, order_n, fragments = 0, 0, 0, []
    for page in gt.pages.values():
        present = [p for p in page.strip_ids if p is not None]
        if not present:
            continue
        pos = [position[p] for p in present]
        chains = {c for c, _ in pos}
        fragments.append(len(chains))
        if len(chains) == 1 and all(pos[i + 1][1] == pos[i][1] + 1 for i in range(len(pos) - 1)):
            perfect += 1
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if pos[i][0] == pos[j][0]:
                    order_n += 1
                    order_ok += pos[i][1] < pos[j][1]

    ids = sorted(gt.pieces)
    chain_label = [position[p][0] for p in ids]
    n_pages = sum(1 for f in fragments)

    report = {
        "n_pieces": len(gt.pieces),
        "n_pages": n_pages,
        "n_docs": len({t.doc_id for t in gt.pieces.values()}),
        "n_true_pairs": len(pairs),
        "neighbor_accuracy": len(hit) / len(pairs) if pairs else 1.0,
        "strict_neighbor_acc": len(strict) / len(pairs) if pairs else 1.0,
        "join_precision": len(hit) / scored_joins if scored_joins else 1.0,
        "perfect_page_rate": perfect / n_pages if n_pages else 1.0,
        "order_accuracy": order_ok / order_n if order_n else 1.0,
        "mean_chains_per_page": sum(fragments) / n_pages if n_pages else 0.0,
        "page_ari": ari(chain_label, [gt.pieces[p].page_id for p in ids]),
        "doc_ari": ari(chain_label, [gt.pieces[p].doc_id for p in ids]),
        "flip_accuracy": sum(orient_ok.values()) / len(orient_ok) if orient_ok else 1.0,
        "literature_accuracy": literature_accuracy(Solution(chains=upright_chains), pairs, page_first, page_last),
        "neighbor_accuracy_by_cut": {
            k: {"n": by_kind_total[k], "accuracy": by_kind_hit[k] / by_kind_total[k]}
            for k in sorted(by_kind_total)
        },
    }

    if sol.joins:
        bins = defaultdict(lambda: [0, 0])
        for a, b, conf in sol.joins:
            key = min(int(conf * 5), 4)
            bins[key][0] += 1
            bins[key][1] += (a, b) in pairs
        report["join_calibration"] = {
            f"{k / 5:.1f}-{(k + 1) / 5:.1f}": {"n": n, "accuracy": c / n}
            for k, (n, c) in sorted(bins.items())
        }
    return report


def format_report(r: dict) -> str:
    lines = [f"{r['n_pieces']} pieces, {r['n_pages']} pages, {r['n_docs']} docs, "
             f"{r['n_true_pairs']} true pairs"]
    for k in ["neighbor_accuracy", "strict_neighbor_acc", "join_precision", "perfect_page_rate",
              "order_accuracy", "page_ari", "doc_ari", "flip_accuracy", "literature_accuracy"]:
        lines.append(f"  {k:<22}{r[k]:.3f}")
    lines.append(f"  {'mean_chains_per_page':<22}{r['mean_chains_per_page']:.2f}")
    lines.append("  neighbor accuracy by cut type:")
    for k, v in r["neighbor_accuracy_by_cut"].items():
        lines.append(f"    {k:<20}{v['accuracy']:.3f}  (n={v['n']})")
    if "join_calibration" in r:
        lines.append("  join confidence calibration:")
        for k, v in r["join_calibration"].items():
            lines.append(f"    {k:<20}{v['accuracy']:.3f}  (n={v['n']})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a solution.json against a dataset's ground truth")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("solution", type=Path)
    ap.add_argument("--json", type=Path, help="also write the report here")
    args = ap.parse_args()
    gt = GroundTruth.load(args.dataset / "ground_truth.json")
    manifest_ids = {p["id"] for p in load_manifest(args.dataset)["pieces"]}
    report = evaluate(gt, Solution.load(args.solution), manifest_ids)
    print(format_report(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
