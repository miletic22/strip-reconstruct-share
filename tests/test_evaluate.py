import pytest

from strip.baselines import oracle
from strip.contract import GroundTruth, PageTruth, PieceTruth, Solution
from strip.evaluate import InvalidSolution, ari, evaluate


def make_gt(pages: dict[str, list[str | None]], flipped=()) -> GroundTruth:
    pieces, page_truth = {}, {}
    for page_id, ids in pages.items():
        doc_id = page_id.split("/")[0]
        for k, pid in enumerate(ids):
            if pid is None:
                continue
            pieces[pid] = PieceTruth(pid, doc_id, page_id, k, len(ids), pid in flipped, 0.0,
                                     0.0, 0.0, "text", "text", 0.1)
        page_truth[page_id] = PageTruth(page_id, doc_id, "", 100, 100, list(ids))
    return GroundTruth(1, pieces, page_truth)


GT = make_gt({"d1/p0": ["a", "b", "c"], "d1/p1": ["d", "e"], "d2/p0": ["f", "g", "h"]})


def test_oracle_scores_perfect():
    r = evaluate(GT, oracle(GT))
    for k in ["neighbor_accuracy", "join_precision", "perfect_page_rate", "order_accuracy",
              "page_ari", "flip_accuracy"]:
        assert r[k] == pytest.approx(1.0), k


def test_concatenated_pages_are_not_penalised():
    sol = Solution(chains=[["a", "b", "c", "d", "e", "f", "g", "h"]])
    r = evaluate(GT, sol)
    assert r["neighbor_accuracy"] == 1.0
    assert r["join_precision"] == 1.0
    assert r["perfect_page_rate"] == 1.0


def test_reversed_page_has_zero_neighbors_but_counted_in_order():
    sol = Solution(chains=[["c", "b", "a"], ["d", "e"], ["f", "g", "h"]])
    r = evaluate(GT, sol)
    assert r["neighbor_accuracy"] == pytest.approx(3 / 5)
    assert r["order_accuracy"] == pytest.approx((0 + 1 + 3) / (3 + 1 + 3))
    assert r["perfect_page_rate"] == pytest.approx(2 / 3)


def test_missing_piece_makes_gap_pair():
    gt = make_gt({"d1/p0": ["a", None, "c"]})
    r = evaluate(gt, Solution(chains=[["a", "c"]]))
    assert r["neighbor_accuracy"] == 1.0
    assert r["neighbor_accuracy_by_cut"]["gap"]["n"] == 1


def test_flips_only_affect_strict_metric():
    gt = make_gt({"d1/p0": ["a", "b"]}, flipped={"b"})
    r = evaluate(gt, Solution(chains=[["a", "b"]]))
    assert r["neighbor_accuracy"] == 1.0
    assert r["strict_neighbor_acc"] == 0.0
    assert r["flip_accuracy"] == 0.5


def test_invalid_solutions_rejected():
    with pytest.raises(InvalidSolution):
        evaluate(GT, Solution(chains=[["a", "a", "b"]]))
    with pytest.raises(InvalidSolution):
        evaluate(GT, Solution(chains=[["a", "b"]]))


def test_calibration_bins():
    sol = Solution(chains=[["a", "b", "c"], ["d", "e"], ["f", "g", "h"]],
                   joins=[("a", "b", 0.95), ("b", "c", 0.9), ("a", "e", 0.1)])
    cal = evaluate(GT, sol)["join_calibration"]
    assert cal["0.8-1.0"] == {"n": 2, "accuracy": 1.0}
    assert cal["0.0-0.2"] == {"n": 1, "accuracy": 0.0}


def test_ari_bounds():
    assert ari([0, 0, 1, 1], ["x", "x", "y", "y"]) == pytest.approx(1.0)
    assert ari([0, 1, 0, 1], ["x", "x", "y", "y"]) < 0.01


def test_literature_accuracy_counts_page_boundaries():
    sol = Solution(chains=[["a", "b", "c", "d", "e", "f", "g", "h"]])
    assert evaluate(GT, sol)["literature_accuracy"] == 1.0
    sol = Solution(chains=[["a", "c", "b"], ["d", "e"], ["f", "g", "h"]])
    # joins a-c, c-b wrong; b-d wrong (b is not a page's last strip); d-e, e-f, f-g, g-h right
    assert evaluate(GT, sol)["literature_accuracy"] == pytest.approx(4 / 7)


def test_page_reconstructed_upside_down_is_not_scored_zero():
    """A perfect page turned 180°: reversed order, every piece flipped (regression)."""
    gt = make_gt({"d1/p0": ["a", "b", "c"]})
    r = evaluate(gt, Solution(chains=[["c", "b", "a"]], flipped=["a", "b", "c"]))
    assert r["neighbor_accuracy"] == 1.0          # same contacts, seen upside down
    assert r["strict_neighbor_acc"] == 0.0        # but every orientation is wrong
    assert r["perfect_page_rate"] == 1.0
    assert r["literature_accuracy"] == 1.0
    assert r["flip_accuracy"] == 0.0


def test_reversed_order_without_flips_is_still_wrong():
    gt = make_gt({"d1/p0": ["a", "b", "c"]})
    r = evaluate(gt, Solution(chains=[["c", "b", "a"]]))
    assert r["neighbor_accuracy"] == 0.0
