"""strip.join_cal: the Platt map of pile join margins, and the shipped calibration files."""
from pathlib import Path

import numpy as np
import pytest

from strip import join_cal

MODELS = Path(__file__).resolve().parents[1] / "models/scale"


def test_fit_recovers_known_map():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 4, 20000)
    y = rng.random(len(m)) < 1 / (1 + np.exp(-(0.3 * m + 2.0)))
    cal = join_cal.fit(1 / (1 + np.exp(-m)), y)
    assert cal["kind"] == join_cal.KIND
    assert cal["a"] == pytest.approx(0.3, abs=0.03) and cal["b"] == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("feed", ["normal", "sideways"])
def test_shipped_map_keeps_review_order(feed):
    cal = join_cal.load(MODELS / f"pile_join_cal_{feed}.json")
    conf = np.r_[0.0, np.sort(np.random.default_rng(1).random(1000)), 1.0]
    p = join_cal.apply(cal, conf)
    assert np.all((p > 0) & (p < 1))
    assert np.all(np.diff(p[1:-1]) > 0)          # strictly increasing inside (0, 1)


def test_rejects_other_files(tmp_path):
    (tmp_path / "x.json").write_text('{"kind": "isotonic"}')
    with pytest.raises(ValueError):
        join_cal.load(tmp_path / "x.json")
