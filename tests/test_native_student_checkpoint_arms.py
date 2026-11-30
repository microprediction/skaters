"""Validate the same observed-scale density, quantiles and CRPS the writer uses."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from student_checkpoint_arms import registry

pytest.importorskip("scipy")
from scipy import integrate, stats
from student_mixture import StudentMixture


@pytest.mark.parametrize("weights,df,loc,scale", [
    ([1.], [3.5], [-0.2], [1.7]),
    ([0.1, 0.9], [2., 6.], [0., 1.], [0.1, 2.]),
    ([0.3, 0.7], [3.5, 8.], [-2., 1.5], [0.3, 2.1]),
])
def test_native_density_and_scores(weights, df, loc, scale):
    law = StudentMixture(weights, df, loc, scale)
    components = stats.t(df, loc=loc, scale=scale)
    for p in (0.05, 0.5, 0.95):
        assert np.dot(weights, components.cdf(law.quantile(p))) == pytest.approx(p)
    for y in (-10., 0., 25.):
        assert law.logpdf(y) == pytest.approx(np.log(np.dot(weights, components.pdf(y))))
        lower = integrate.quad(lambda x: np.dot(weights, components.cdf(x))**2, -np.inf, y)[0]
        upper = integrate.quad(lambda x: np.dot(weights, components.sf(x))**2, y, np.inf)[0]
        assert law.crps(y) == pytest.approx(lower + upper, rel=3e-7)


def test_score_rescaling_on_small_changes_and_one_step_registry():
    a = StudentMixture([1, 2], [4, 10], [-1, 2], [1, 2])
    b = StudentMixture([1, 2], [4, 10], [-1e-8, 2e-8], [1e-8, 2e-8])
    assert b.logpdf(0.) == pytest.approx(a.logpdf(0.) - np.log(1e-8))
    assert b.crps(0.) / 1e-8 == pytest.approx(a.crps(0.))
    assert b.quantile(.95) / 1e-8 == pytest.approx(a.quantile(.95))
    assert set(registry(1)) == {"Toto-1.0-native", "Lag-Llama(relative-calendar)"}
    assert registry(2) == {}


def test_float32_boundary_preserves_an_infinite_variance():
    law = StudentMixture([0.001, 0.999], [2., 5.], [0., 1.], [0.01, 0.02])
    assert np.isinf(law.std)
    assert np.isfinite([law.mean, law.logpdf(0.), law.crps(0.)]).all()
