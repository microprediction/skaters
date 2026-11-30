"""Levels-fed foundation-model arms: the level path rebuilt from the changes and
an end anchor must be exact, and the quantile map back to the change exact."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
aa = pytest.importorskip("arm_adapters")


def _with(anchor, ctx, test):
    aa.LEVEL_ANCHOR, aa.CTX, aa.TEST = anchor, ctx, test


@pytest.fixture(autouse=True)
def _restore():
    keep = (aa.LEVEL_ANCHOR, aa.CTX, aa.TEST)
    yield
    aa.LEVEL_ANCHOR, aa.CTX, aa.TEST = keep


def test_plain_difference_path_is_exact():
    # levels 10, 12, 11, 15, 14, 18 -> changes 2, -1, 4, -1, 4; anchor = last level 18.
    # CTX=2, TEST=2: test steps are the 4th and 5th change. The windows end on the
    # level BEFORE each: (11, 15) -> last 15 and (15, 14) -> last 14.
    _with((18.0, False), 2, 2)
    ctx, last, is_log = aa._level_ctx_batch([2.0, -1.0, 4.0, -1.0, 4.0])
    assert not is_log
    assert ctx.tolist() == [[11.0, 15.0], [15.0, 14.0]]
    assert last.tolist() == [15.0, 14.0]
    # a level quantile of 16 before a last level of 15 is a change of +1
    q = aa._level_q_to_change(np.array([[16.0], [13.0]]), last, False)
    assert q.ravel().tolist() == [1.0, -1.0]


def test_log_difference_path_is_exact():
    lv = [100.0, 110.0, 99.0, 108.9, 119.79]
    ch = [math.log(b / a) for a, b in zip(lv[:-1], lv[1:])]
    _with((lv[-1], True), 2, 2)
    ctx, last, is_log = aa._level_ctx_batch(ch)
    assert is_log
    assert ctx == pytest.approx(np.array([[110.0, 99.0], [99.0, 108.9]]), rel=1e-12)
    # the level quantile equal to the realised next level maps to the realised change
    q = aa._level_q_to_change(np.array([[108.9], [119.79]]), last, True)
    assert q.ravel() == pytest.approx(ch[-2:], rel=1e-12)


def test_no_anchor_is_an_error():
    _with(None, 2, 2)
    with pytest.raises(ValueError):
        aa._level_ctx_batch([1.0, 2.0, 3.0, 4.0, 5.0])
