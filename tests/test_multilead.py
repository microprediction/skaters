"""Multi-lead adapters: one K-step request per origin, split into leads 1..K, must
line up with the per-lead arms (the model asked for j steps, step j kept) target by
target. A dummy model that is self-consistent across requested horizons by
construction makes the two agree exactly, which checks the indexing; any gap on a
real model is then the model's own inconsistency."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "benchmarks")]
pytest.importorskip("torch")
import arm_adapters as aa  # noqa: E402

LEVELS = aa.LEVELS9


def dummy_all_steps(contexts, K):
    """Step s from a context: its last value plus s times a context-dependent spread."""
    c = np.asarray(contexts, dtype=float)
    last, spread = c[:, -1], 0.1 + np.abs(c[:, -5:]).mean(axis=1)
    z = np.asarray(LEVELS) - 0.5
    return np.stack([np.stack([last[i] + s * spread[i] * (1 + z) for s in range(1, K + 1)])
                     for i in range(len(c))])            # (n, K, levels)


def dummy_per_lead(ch, h):
    """What a per-lead arm does: contexts as in make_registry(h), ask for h steps, keep step h."""
    source = ch if h == 1 else ch[:len(ch) - (h - 1)]
    contexts = np.asarray(aa.fs._ctx_batch(source), dtype=np.float32)
    return dummy_all_steps(contexts, h)[:, h - 1, :]


def _series(n=400, seed=3):
    r = np.random.default_rng(seed)
    return list(np.cumsum(r.normal(size=n)) * 0.1 + r.normal(size=n))


@pytest.mark.parametrize("K", [1, 2, 5, 12])
def test_split_matches_per_lead_exactly(K):
    ch = _series()
    full = dummy_all_steps(aa._multilead_contexts(ch, K), K)
    by_lead = aa.multilead_from_full(full, K)
    assert sorted(by_lead) == list(range(1, K + 1))
    for j in range(1, K + 1):
        per = dummy_per_lead(ch, j)
        assert by_lead[j].shape == (aa.TEST, len(LEVELS))
        np.testing.assert_array_equal(by_lead[j], per.astype(by_lead[j].dtype))


def test_rows_use_only_data_before_the_origin():
    """Changing the last value of the series moves only forecasts whose origin is the end."""
    ch = _series()
    K = 6
    base = aa.multilead_from_full(dummy_all_steps(aa._multilead_contexts(ch, K), K), K)
    ch2 = list(ch)
    ch2[-1] += 100.0                       # the final target: no context may contain it
    moved = aa.multilead_from_full(dummy_all_steps(aa._multilead_contexts(ch2, K), K), K)
    for j in range(1, K + 1):
        np.testing.assert_array_equal(base[j], moved[j])


def test_laplace_one_pass_at_k1_is_laplace_dists():
    ch = _series(300)
    one = aa.laplace_multilead(ch, 1)[1]
    ref = aa.laplace_dists(ch, 1)
    assert len(one) == len(ref) == aa.TEST
    for a, b in zip(one, ref):
        for p in (0.05, 0.5, 0.95):
            assert a.quantile(p) == b.quantile(p)


def test_laplace_multilead_targets_align():
    """Lead j of target t is issued after y[t-j]: perturbing y[t-1] cannot move lead 2's forecast of t."""
    ch = _series(300)
    K = 3
    base = aa.laplace_multilead(ch, K)
    ch2 = list(ch)
    ch2[-2] += 50.0                         # y at the second-last position
    moved = aa.laplace_multilead(ch2, K)
    # the last target (index TEST-1) at lead 2 was issued after y[n-3]: unchanged
    assert base[2][-1].quantile(0.5) == moved[2][-1].quantile(0.5)
    # at lead 1 it was issued after y[n-2]: changed
    assert base[1][-1].quantile(0.5) != moved[1][-1].quantile(0.5)
