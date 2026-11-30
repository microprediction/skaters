"""har() scale transform (benchmarks/pool_transforms.py, issue #414).

Closed-form check on a hand-computed, non-degenerate case, plus the
forward/inverse consistency, unit invariance and zero-change robustness the
QLIKE fit relies on.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from skaters.dist import Dist  # noqa: E402

pt = pytest.importorskip("pool_transforms")

PHI1 = 0.5 * (1.0 + math.erf(1.0 / math.sqrt(2.0)))


def _run(fwd, ys):
    st, zs = None, []
    for y in ys:
        z, st = fwd(y, st)
        zs.append(z)
    return zs, st


def test_hand_computed_sigma():
    # windows (1, 2), lr=0 so c stays at (0.1, 0.45, 0.45); mean/slow alpha 0.5.
    # y = 0, 1, -1:
    #   y=0 seeds mu=0.
    #   y=1: dev=1, no vbar yet -> sigma=|dev|=1, z=1; mu=0.5, vbar=0.5, buf=[1].
    #   y=-1: dev=-1.5, vb=0.5/(1-0.5)=1, f=0.1+0.45+0.45=1 -> sigma=1, z=-1.5;
    #         mu=-0.25, vbar=0.25+0.5*2.25=1.375, buf=[1, 2.25].
    # Predictive for the next y: vb = 1.375/(1-0.25) = 11/6,
    #   sigma^2 = 0.1*vb + 0.45*2.25 + 0.45*(1+2.25)/2 = 11/60 + 1.0125 + 0.73125.
    fwd, inv = pt.har(windows=(1, 2), lr=0.0, mean_alpha=0.5, slow_alpha=0.5)
    zs, st = _run(fwd, [0.0, 1.0, -1.0])
    assert zs[1] == pytest.approx(1.0)
    assert zs[2] == pytest.approx(-1.5)
    var = 11.0 / 60.0 + 1.0125 + 0.73125
    (d,) = inv([Dist.gaussian(0.0, 1.0)], st)
    assert d.cdf(-0.25) == pytest.approx(0.5, abs=1e-12)
    assert d.cdf(-0.25 + math.sqrt(var)) == pytest.approx(PHI1, abs=1e-9)


@pytest.mark.parametrize("loss", ["qlike", "mse"])
def test_forward_matches_inverse(loss):
    # The predictive issued after y_t, evaluated at y_{t+1}, must equal Phi of
    # the forward output for y_{t+1}: the same past-only sigma on both sides.
    rng = np.random.default_rng(3)
    ys = rng.standard_normal(300) * np.exp(np.sin(np.arange(300) / 20.0))
    fwd, inv = pt.har(loss=loss)
    st = None
    for t, y in enumerate(ys):
        if t >= 30:
            (d,) = inv([Dist.gaussian(0.0, 1.0)], st)
            p = d.cdf(float(y))
        z, st = fwd(float(y), st)
        if t >= 30:
            assert p == pytest.approx(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), abs=1e-9)


@pytest.mark.parametrize("loss", ["qlike", "mse"])
def test_unit_invariant(loss):
    rng = np.random.default_rng(5)
    ys = rng.standard_t(4, 400)
    za, _ = _run(pt.har(loss=loss)[0], ys)
    zb, _ = _run(pt.har(loss=loss)[0], ys * 1e4)
    assert np.allclose(za, zb, rtol=1e-7, atol=1e-9)


def test_zero_changes_stay_finite():
    ys = [0.0] * 50 + [1.0, 0.0, 0.0, -2.0] + [0.0] * 50 + [0.5]
    fwd, inv = pt.har(loss="qlike")
    zs, st = _run(fwd, ys)
    assert all(math.isfinite(z) for z in zs)
    (d,) = inv([Dist.gaussian(0.0, 1.0)], st)
    assert math.isfinite(d.logpdf(0.0))


# ---- analog() (orbit) mean transform --------------------------------------

def test_analog_hand_computed():
    # m=1, K=2 on y = 0, 1, 0, 1, 0. After the fifth value the current window
    # is [0]; past windows [0],[1],[0],[1] have successors 1, 0, 1, 0 and
    # squared distances 0, 1, 0, 1. The two nearest (d=0) both say 1; d_K = 0
    # so the forecast is their plain mean: 1.
    fwd, inv = pt.analog(m=1, K=2, window=50)
    st = None
    for y in [0.0, 1.0, 0.0, 1.0, 0.0]:
        z, st = fwd(y, st)
    (d,) = inv([Dist.gaussian(0.0, 1.0)], st)
    assert d.cdf(1.0) == pytest.approx(0.5, abs=1e-12)


def test_analog_recovers_exact_orbit():
    # On an exactly periodic series the nearest past windows are exact
    # revisits, so the residual is zero once two full cycles have been seen.
    cyc = [0.0, 2.0, 5.0, 1.0, -3.0, -1.0, 4.0]
    fwd, _ = pt.analog(m=3, K=2, window=200)
    st, zs = None, []
    for t in range(70):
        z, st = fwd(cyc[t % 7], st)
        zs.append(z)
    assert max(abs(z) for z in zs[35:]) < 1e-12


def test_analog_is_past_only():
    # the residual at t must not depend on y_t's own value beyond y_t - a_t
    rng = np.random.default_rng(7)
    ys = list(rng.standard_normal(80))
    fwd, _ = pt.analog()
    st = None
    for y in ys[:-1]:
        _, st = fwd(y, st)
    a = st["pred"]
    z1, _ = fwd(ys[-1], {"buf": list(st["buf"]), "pred": a})
    z2, _ = fwd(ys[-1] + 3.0, {"buf": list(st["buf"]), "pred": a})
    assert z2 - z1 == pytest.approx(3.0)


def test_analog_lc_hand_computed():
    # m=0, K=1: match on the level alone. y = 1, 1, -2, 1, 1 gives levels
    # 1, 2, 0, 1, 2. The present level is 2; the only past moment at level 2
    # (the second) was followed by -2, so the forecast of the next change is -2.
    fwd, inv = pt.analog_lc(m=0, K=1, window=50)
    st = None
    for y in [1.0, 1.0, -2.0, 1.0, 1.0]:
        _, st = fwd(y, st)
    (d,) = inv([Dist.gaussian(0.0, 1.0)], st)
    assert d.cdf(-2.0) == pytest.approx(0.5, abs=1e-12)


def test_analog_lc_level_separates_what_changes_cannot():
    # A bounded sawtooth: +1 steps up to a ceiling of 3, then one -3 reset.
    # The last two changes (+1, +1) occur both mid-ramp (followed by +1) and at
    # the ceiling (followed by -3); only the level tells them apart.
    ys = [1.0, 1.0, 1.0, -3.0] * 12
    fa, _ = pt.analog_lc(m=2, K=1, window=200, level_weight=4.0)
    st, zs = None, []
    for y in ys:
        z, st = fa(y, st)
        zs.append(z)
    assert max(abs(z) for z in zs[20:]) < 1e-12


def test_pool_transforms_imports_without_numpy_or_scipy():
    # har/analog/analog_lc/integrate are pure Python; importing the module must
    # not pull in numpy or scipy (it used to, through a top-level nns_ideas import).
    import subprocess
    code = ("import sys; sys.path.insert(0, 'benchmarks'); sys.path.insert(0, 'src'); "
            "import pool_transforms as pt; pt.analog(); pt.analog_lc(); pt.har(); pt.integrate(); "
            "bad = [m for m in ('numpy', 'scipy') if m in sys.modules]; "
            "assert not bad, bad")
    root = os.path.join(os.path.dirname(__file__), "..")
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
