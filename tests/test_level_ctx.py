"""Levels-fed foundation-model arms: the contexts are the ACTUAL levels behind
the cached change series, and the quantile map back to the change is exact,
including for a series that does not move."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
aa = pytest.importorskip("arm_adapters")


def _with(path, is_log, ctx, test):
    aa.LEVEL_PATH = path
    aa.LEVEL_ANCHOR = None if path is None else (path[-1], is_log)
    aa.CTX, aa.TEST = ctx, test


@pytest.fixture(autouse=True)
def _restore():
    keep = (aa.LEVEL_ANCHOR, aa.LEVEL_PATH, aa.CTX, aa.TEST)
    yield
    aa.LEVEL_ANCHOR, aa.LEVEL_PATH, aa.CTX, aa.TEST = keep


def test_plain_difference_contexts_are_the_file_levels():
    # levels 10, 12, 11, 15, 14, 18 -> changes 2, -1, 4, -1, 4.
    # CTX=2, TEST=2: the test steps are the 4th and 5th change. The windows end on
    # the level BEFORE each: (11, 15) -> last 15 and (15, 14) -> last 14.
    _with([10.0, 12.0, 11.0, 15.0, 14.0, 18.0], False, 2, 2)
    ctx, last, is_log = aa._level_ctx_batch([2.0, -1.0, 4.0, -1.0, 4.0])
    assert not is_log
    assert ctx.tolist() == [[11.0, 15.0], [15.0, 14.0]]
    assert last.tolist() == [15.0, 14.0]
    # a level quantile of 16 before a last level of 15 is a change of +1
    q = aa._level_q_to_change(np.array([[16.0], [13.0]]), last, False)
    assert q.ravel().tolist() == [1.0, -1.0]


def test_truncated_change_series_uses_the_tail_of_the_path():
    # run_arm passes the last HIST changes; the path is longer. The contexts must
    # come from the END of the path.
    path = [1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0]          # changes 1, 2, 3, 4, 5, 6
    _with(path, False, 2, 2)
    ctx, last, _ = aa._level_ctx_batch([3.0, 4.0, 5.0, 6.0])   # the last four changes
    assert ctx.tolist() == [[7.0, 11.0], [11.0, 16.0]]
    assert last.tolist() == [11.0, 16.0]


def test_log_difference_maps_back_through_the_log():
    lv = [100.0, 110.0, 99.0, 108.9, 119.79]
    ch = [math.log(b / a) for a, b in zip(lv[:-1], lv[1:])]
    _with(lv, True, 2, 2)
    ctx, last, is_log = aa._level_ctx_batch(ch)
    assert is_log
    assert ctx.tolist() == [[110.0, 99.0], [99.0, 108.9]]
    # the level quantile equal to the realised next level maps to the realised
    # change, up to the float32 rounding of the last level (1e-7 relative)
    q = aa._level_q_to_change(np.array([[108.9], [119.79]]), last, True)
    assert q.ravel() == pytest.approx(ch[-2:], abs=1e-6)


@pytest.mark.parametrize("is_log", [False, True])
def test_no_change_forecast_is_exactly_zero(is_log):
    # A model run in float32 that forecasts "no change" returns float32(last).
    # 3.65 is not representable in float32; the change must still be exactly 0.
    last = np.array([3.65, 0.1, 6735609.3])
    q = np.asarray(last, dtype=np.float32).astype(float)[:, None]
    out = aa._level_q_to_change(q, last, is_log)
    assert out.ravel().tolist() == [0.0, 0.0, 0.0]


def test_no_levels_is_an_error():
    _with(None, False, 2, 2)
    with pytest.raises(ValueError):
        aa._level_ctx_batch([1.0, 2.0, 3.0, 4.0, 5.0])
