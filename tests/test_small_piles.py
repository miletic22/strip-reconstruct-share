import json

import numpy as np
import pytest
import torch

from strip.deep.compat import load_calibration
from strip.scale import shortlist


@pytest.mark.parametrize("flips", [False, True])
def test_shortlist_on_a_pile_smaller_than_k(flips):
    m = 10                                                # 5 strips with flips: far fewer than k = 48
    g = torch.Generator().manual_seed(0)
    eb = torch.randn(m, 64, 8, generator=g).half()
    et = torch.randn(m, 64, 8, generator=g).half()
    idx = shortlist(eb, et, 48, flips=flips)
    assert idx.shape == (m, m - (2 if flips else 1))
    for i, row in enumerate(idx):
        assert i not in row and (not flips or (i ^ 1) not in row)
        assert len(set(row.tolist())) == len(row)


def test_missing_calibration_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_calibration(tmp_path / "calibration.json")
    assert load_calibration("none") == {}
    (tmp_path / "c.json").write_text(json.dumps({"edge": {"b": 1.0}}))
    assert load_calibration(tmp_path / "c.json") == {"edge": {"b": 1.0}}
