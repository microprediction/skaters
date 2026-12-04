"""Check which observations reach EpICL at each rolling forecast origin."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import arm_adapters as aa
import week_study


ARM = "EpICL-large(q99)"


@pytest.mark.parametrize("h", [1, 3])
def test_rolling_context_and_predictive_quantiles(monkeypatch, h):
    monkeypatch.setattr(aa, "CTX", 20)
    monkeypatch.setattr(aa, "TEST", 13)  # Includes a partial second block.
    monkeypatch.setattr(aa, "_epicl_weights", lambda: "checkpoint")
    ch = np.arange(64, dtype=float)
    targets = iter(range(len(ch) - aa.TEST, len(ch)))
    starts = iter(range(len(ch) - aa.TEST, len(ch), aa.KUMO_STRIDE))

    class Regressor:
        def __init__(self, **kwargs):
            assert kwargs == dict(size="large", n_estimators=4, kv_cache=True,
                                  device=aa.DEVICE, weights="checkpoint")

        def fit(self, features, labels):
            end = next(starts) - h + 1
            first_label = end - aa.CTX + aa.KUMO_LAGS + h - 1
            np.testing.assert_array_equal(labels, ch[first_label:end])
            for row, label in zip(features, labels):
                stop = int(label) - h + 1
                np.testing.assert_array_equal(row, ch[stop - aa.KUMO_LAGS:stop])

        def predict_quantiles(self, query, alphas):
            end = next(targets) - h + 1
            np.testing.assert_array_equal(query, ch[None, end - aa.KUMO_LAGS:end])
            np.testing.assert_allclose(alphas, np.arange(1, 100) / 100)
            return query[0, -1] + np.asarray(alphas)[None, :]

    monkeypatch.setitem(sys.modules, "epicl", SimpleNamespace(EpICLRegressor=Regressor))
    assert week_study.MODELS[ARM][0] == ".venv-epicl"
    dists = aa.make_registry(h)[ARM](ch)
    assert len(dists) == aa.TEST
    np.testing.assert_allclose([d.quantile(0.5) for d in dists], ch[-aa.TEST:] - h + 0.5)
    assert next(targets, None) is None and next(starts, None) is None


def test_invalid_late_forecast_discards_series(monkeypatch):
    class Regressor:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, labels):
            pass

        def predict_quantiles(self, query, alphas):
            values = np.asarray(alphas)[None, :].copy()
            if query[0, -1] == 98:
                values[0, 0] = np.nan
            return values

    monkeypatch.setitem(sys.modules, "epicl", SimpleNamespace(EpICLRegressor=Regressor))
    monkeypatch.setattr(aa, "_epicl_weights", lambda: "checkpoint")
    monkeypatch.setattr(aa, "CTX", 20)
    monkeypatch.setattr(aa, "TEST", 2)
    assert aa.epicl_dists(np.arange(100)) is None


def test_constant_training_targets(monkeypatch):
    # A constant observed change can be nonzero. The next target is held out.
    monkeypatch.setitem(sys.modules, "epicl", SimpleNamespace(EpICLRegressor=lambda **kwargs: None))
    monkeypatch.setattr(aa, "_epicl_weights", lambda: "checkpoint")
    monkeypatch.setattr(aa, "TEST", 1)
    dist, = aa.epicl_dists([-2.0] * aa.CTX + [100.0])
    assert dist.mean == -2.0
    assert dist.std == pytest.approx(1e-9)


def test_forecast_with_released_weights(monkeypatch):
    pytest.importorskip("epicl")
    monkeypatch.setattr(aa, "TEST", 2)
    ch = np.random.default_rng(17).normal(size=aa.CTX + aa.TEST)
    dists = aa.make_registry(1)[ARM](ch)
    assert len(dists) == aa.TEST
    for dist, y in zip(dists, ch[-aa.TEST:]):
        assert dist.quantile(0.01) < dist.quantile(0.5) < dist.quantile(0.99)
        assert np.isfinite(dist.logpdf(y))
