from strip.benchmark import order_accuracy, single_page
from test_evaluate import make_gt


def test_order_accuracy():
    assert order_accuracy(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert order_accuracy(["c", "b", "a"], ["a", "b", "c"]) == 0.0
    assert order_accuracy(["b", "c", "a"], ["a", "b", "c"]) == 0.5


def test_single_page_with_perfect_solver():
    gt = make_gt({"d1/p0": ["a", "b", "c"], "d2/p0": ["d", "e"]})
    truth = {"d1/p0": ["a", "b", "c"], "d2/p0": ["d", "e"]}
    lookup = {p: t for t in truth.values() for p in t}
    r = single_page(gt, lambda ids: lookup[ids[0]])
    assert r["mean"] == 1.0 and r["perfect_pages"] == 1.0
