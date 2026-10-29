import json

import pytest

from strip.contract import GroundTruth, PageTruth, PieceTruth, Solution
from strip.evaluate_damage import by_damage, evaluate_damage, junk, missing, torn, twins


def make(tmp_path):
    """Page P: a b [missing] c d; its photocopy P#copy: a2 b2 c2 d2; strip b torn
    into b (anchor, y 0-50) and fragment bf (y 45-100, its own '#frag' page);
    one junk piece j."""
    pieces, pages = {}, {}

    def add(pid, page, k, n=5, flipped=False):
        pieces[pid] = PieceTruth(pid, "D", page, k, n, flipped, 0, 10.0 * k, 10.0 * k + 10, "text", "text", 0.1)

    for k, pid in [(0, "a"), (1, "b"), (3, "c"), (4, "d")]:
        add(pid, "P/p0", k)
    pages["P/p0"] = PageTruth("P/p0", "D", "", 100, 100, ["a", "b", None, "c", "d"])
    for k, pid in [(0, "a2"), (1, "b2"), (3, "c2"), (4, "d2")]:
        add(pid, "P/p0#copy", k)
    pages["P/p0#copy"] = PageTruth("P/p0#copy", "D", "", 100, 100, ["a2", "b2", None, "c2", "d2"])
    add("bf", "P/p0#frag1.1", 1)
    pages["P/p0#frag1.1"] = PageTruth("P/p0#frag1.1", "D", "", 100, 100, ["bf"])
    add("j", "_junk/j", 0, 1)
    pages["_junk/j"] = PageTruth("_junk/j", "_junk", "", 0, 0, ["j"])
    gt = GroundTruth(1, pieces, pages)
    gt.save(tmp_path / "ground_truth.json")
    data = json.loads((tmp_path / "ground_truth.json").read_text())
    data["damage"] = {"b": {"torn": {"segment": 0}}, "bf": {"torn": {"segment": 1}},
                      "a2": {"duplicate_of": "a"}, "b2": {"duplicate_of": "b"},
                      "c2": {"duplicate_of": "c"}, "d2": {"duplicate_of": "d"},
                      "c": {"wrinkle": 0.5}, "j": {"junk": True}}
    data["segments"] = {"b": {"page_id": "P/p0", "strip_index": 1, "fragments": [
        {"piece_id": "b", "segment": 0, "y0_px": 0, "y1_px": 50},
        {"piece_id": "bf", "segment": 1, "y0_px": 45, "y1_px": 100}]}}
    (tmp_path / "ground_truth.json").write_text(json.dumps(data))
    return GroundTruth.load(tmp_path / "ground_truth.json"), data


def test_damage_metrics(tmp_path):
    gt, data = make(tmp_path)
    # both copies right, fragment bf on its own, junk left alone
    sol = Solution(chains=[["a", "b", "c", "d"], ["a2", "b2", "c2", "d2"], ["bf"], ["j"]])
    bd = by_damage(gt, sol, data["damage"])
    assert bd["missing"]["accuracy"] == 1.0          # b -> c across the lost strip
    assert bd["duplicate_of"]["accuracy"] == 1.0
    tw = twins(gt, sol, data["damage"], [("a", "a2"), ("b", "b2"), ("x", "y")])
    assert tw["content_accuracy"] == 1.0
    assert tw["cross_copy_joins"] == 0.0
    # the copy was cut at the same positions here, so a/a2 ... are twin strips
    assert tw["detection_precision"] == pytest.approx(2 / 3)
    assert tw["detection_recall"] == 0.5
    mixed = Solution(chains=[["a", "b2", "c", "d"], ["a2", "b", "c2", "d2"], ["bf"], ["j"]])
    tw = twins(gt, mixed, data["damage"])
    assert tw["content_accuracy"] == 1.0 and tw["cross_copy_joins"] == pytest.approx(4 / 6)
    assert junk(gt, sol)["junk_joined_rate"] == 0.0
    m = missing(gt, sol, [{"after": "b", "before": "c"}], est_missing=1)
    assert m["precision_gap"] == 1.0 and m["recall_gap"] == 0.5 and m["count_error"] == 0.0
    assert torn(gt, sol, data["segments"])["column_placement"] == 0.5   # bf alone, b placed


def test_torn_placement_and_junk(tmp_path):
    gt, data = make(tmp_path)
    sol = Solution(chains=[["a", "bf", "c", "d", "j"], ["b"], ["a2", "b2", "c2", "d2"]])
    t = torn(gt, sol, data["segments"], placement={"bf": 40.0, "b": 0.0})
    assert t["column_placement"] == 0.5                 # bf next to a (strip 0, overlapping); b alone
    assert t["offset_mae_px"] == pytest.approx(2.5)
    assert junk(gt, sol)["junk_joined_rate"] == 1.0
    r = evaluate_damage(tmp_path, sol)
    assert set(r) == {"by_damage", "twins", "junk", "missing", "torn"}
