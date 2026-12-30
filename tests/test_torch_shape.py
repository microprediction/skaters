"""skaters.torch parity for the shape transforms: fractional differencing,
power_transform and yeo_johnson (delta-method and exact inverses),
log_transform and gaussianize match the reference to 1e-9 on seeded series,
and their parameters carry finite gradients."""
import math

import pytest

torch = pytest.importorskip("torch")

from skaters.torch import REGISTRY, from_reference                   # noqa: E402
from skaters.torch.parity import check_parity, gradient_check, random_series  # noqa: E402

TOL = 1e-9

# (reference name, kwargs, series kind, zero-mean leaf dists?)
CASES = [
    ("fractional_difference", {"d": 0.2, "window": 30}, "ar", False),
    ("fractional_difference", {"d": 0.4, "window": 30}, "ar", False),
    ("fractional_difference", {}, "ar", False),
    ("power_transform", {"p": 0.5}, "positive", False),
    ("power_transform", {"p": 0.5}, "ar", False),
    ("yeo_johnson", {"lmbda": 0.0}, "ar", False),
    ("yeo_johnson", {"lmbda": 0.0}, "positive", False),
    ("yeo_johnson", {"lmbda": 0.5}, "positive", False),
    ("yeo_johnson", {"lmbda": 0.5}, "ar", False),
    ("power_transform", {"p": 0.5, "exact": True}, "ar", False),
    ("yeo_johnson", {"lmbda": 0.5, "exact": True}, "ar", False),
    ("yeo_johnson", {"lmbda": 0.0, "exact": True}, "positive", False),
    ("log_transform", {}, "positive", False),
    ("log_transform", {"upper": 40.0}, "ar", False),
    ("gaussianize", {}, "ar", False),
    ("gaussianize", {"smooth": True}, "seasonal", False),
    ("gaussianize", {"max_knots": 15, "guard": "delete", "slope_cap": 1.5}, "ar", False),
    ("gaussianize", {"max_knots": 15, "guard": "emin", "slope_cap": 1.5}, "ar", False),
]

# gradient cases: log_transform and gaussianize have no continuous parameter
GRAD_CASES = [c for c in CASES if c[0] not in ("log_transform", "gaussianize")]


@pytest.mark.parametrize("name,kwargs,kind,zm", CASES, ids=lambda c: str(c))
def test_transform_parity(name, kwargs, kind, zm):
    series = random_series(300, seed=0, kind=kind)
    for k in (1, 3):
        r = check_parity(name, kwargs, series, k=k, zero_mean=zm)
        assert r["forward"] < TOL, (name, kwargs, k, r)
        assert r["inverse"] < TOL, (name, kwargs, k, r)


@pytest.mark.parametrize("name,kwargs,kind,zm", GRAD_CASES, ids=lambda c: str(c))
def test_transform_gradients(name, kwargs, kind, zm):
    grads = gradient_check(name, kwargs, random_series(120, seed=2, kind=kind))
    assert grads and all(g is not None and math.isfinite(g) for g in grads.values()), grads


def test_registry_covers_the_cases():
    assert {c[0] for c in CASES} <= set(REGISTRY)


def test_exact_inverse_is_a_pushforward():
    from skaters.torch.pushforward import TorchPushforwardDist
    from skaters.torch.dist import TorchDist
    for name, kw in (("power_transform", {"p": 0.5}), ("yeo_johnson", {"lmbda": 0.5})):
        t = from_reference(name, exact=True, **kw)
        _, st = t(1.0, None)
        d = t.inverse_k([TorchDist.gaussian(0.3, 0.8)], st)[0]
        assert isinstance(d, TorchPushforwardDist)


def test_power_transform_gradient_is_finite_at_exact_zero():
    """An exact zero (a repeated value in the level series) must not turn the
    exponent's gradient into NaN: d/dp |y|**p at 0 is 0 * log(0) in autograd.
    Found on the weekly granger training run, where it voided a quarter of the
    windows; values are unchanged by the fix."""
    from skaters.torch.transforms_shape import PowerTransform
    t = PowerTransform(0.5)
    ys = torch.tensor([0.0, 0.0, 1.7, -0.3, 0.0, 2.5], dtype=torch.float64)
    out = torch.stack([t._fwd(y) for y in ys])
    back = torch.stack([t._inv(v) for v in out])
    (out.sum() + back.sum()).backward()
    assert torch.isfinite(t.p.grad).all()
    p = float(t.p.detach())
    expect = [math.copysign(abs(float(y)) ** p, float(y)) for y in ys]
    assert [float(v) for v in out] == expect
    assert torch.allclose(back, ys)


def test_yeo_johnson_limit_gradients_analytic():
    """YeoJohnson must preserve the nonzero lambda gradient (and exact values)
    at its log-limit branches: lmbda=0 on y>=0 and lmbda=2 on y<0."""
    from skaters.torch.transforms_shape import YeoJohnson

    # Forward: at lmbda=0 (y>=0) and lmbda=2 (y<0), dT/dlmbda = +0.5 * log1p(|y|)^2
    for lam, y in ((0.0, 3.0), (2.0, -3.0), (0.0, 0.0)):
        tx = YeoJohnson(lam)
        x = torch.tensor(y, dtype=torch.float64, requires_grad=True)
        z = tx._fwd(x)
        z.backward()
        a = math.log1p(abs(y))
        expect_val = a if y >= 0.0 else -a
        assert math.isclose(float(z.detach()), expect_val, rel_tol=1e-12, abs_tol=1e-12)
        assert tx.lmbda.grad is not None
        assert math.isclose(float(tx.lmbda.grad), 0.5 * a * a, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(x.grad), 1.0 / (1.0 + abs(y)), rel_tol=1e-12, abs_tol=1e-12)

    # Inverse: at lmbda=0 (yp>=0) and lmbda=2 (yp<0), d(inv)/dlmbda = -0.5 * yp^2 * exp(|yp|)
    for lam, yp in ((0.0, 1.5), (2.0, -1.5)):
        tx = YeoJohnson(lam)
        z = torch.tensor(yp, dtype=torch.float64, requires_grad=True)
        y = tx._inv(z)
        y.backward()
        t = abs(yp)
        expect_val = math.expm1(t) if yp >= 0.0 else -math.expm1(t)
        assert math.isclose(float(y.detach()), expect_val, rel_tol=1e-12, abs_tol=1e-12)
        assert tx.lmbda.grad is not None
        assert math.isclose(float(tx.lmbda.grad), -0.5 * t * t * math.exp(t), rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(z.grad), math.exp(t), rel_tol=1e-12, abs_tol=1e-12)

    # Inverse Jacobian: d(_dinv)/dlmbda = -t*(t/2+1)*exp(t) at lmbda=0, +t*(t/2+1)*exp(t) at lmbda=2
    for lam, yp, sign in ((0.0, 1.5, -1.0), (2.0, -1.5, 1.0)):
        tx = YeoJohnson(lam)
        z = torch.tensor(yp, dtype=torch.float64, requires_grad=True)
        dy = tx._dinv(z)
        dy.backward()
        t = abs(yp)
        assert math.isclose(float(dy.detach()), math.exp(t), rel_tol=1e-12, abs_tol=1e-12)
        assert tx.lmbda.grad is not None
        assert math.isclose(float(tx.lmbda.grad), sign * t * (0.5 * t + 1.0) * math.exp(t),
                            rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(z.grad), (-sign) * math.exp(t), rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("lam", [-1e-4, -1e-6, 0.0, 1e-6, 1e-4, 2.0 - 1e-4, 2.0 - 1e-6, 2.0, 2.0 + 1e-6, 2.0 + 1e-4])
@pytest.mark.parametrize("val", [-2.2, 2.2])
def test_yeo_johnson_limit_gradients_finite_diff(lam, val):
    """Autograd lambda derivatives match central finite differences at and near
    lmbda=0 and lmbda=2 on both signs for _fwd, _inv, and _dinv."""
    from skaters.torch.transforms_shape import YeoJohnson

    eps = 1e-6
    for method in ("_fwd", "_inv", "_dinv"):
        tx = YeoJohnson(lam)
        out = getattr(tx, method)(torch.tensor(val, dtype=torch.float64))
        out.backward()
        assert tx.lmbda.grad is not None and math.isfinite(float(tx.lmbda.grad))

        with torch.no_grad():
            hi = float(getattr(YeoJohnson(lam + eps), method)(torch.tensor(val, dtype=torch.float64)))
            lo = float(getattr(YeoJohnson(lam - eps), method)(torch.tensor(val, dtype=torch.float64)))
        fd = (hi - lo) / (2.0 * eps)
        assert math.isclose(float(tx.lmbda.grad), fd, rel_tol=1e-5, abs_tol=1e-6), (
            method, lam, val, float(tx.lmbda.grad), fd
        )


def test_yeo_johnson_limit_overflow_guard_finite_grad():
    """Large inverse inputs at lmbda=0 and lmbda=2 stay finite in value and gradient."""
    from skaters.torch.transforms_shape import YeoJohnson

    for lam, yp in ((0.0, 800.0), (2.0, -800.0)):
        tx = YeoJohnson(lam)
        y = tx._inv(torch.tensor(yp, dtype=torch.float64))
        dy = tx._dinv(torch.tensor(yp, dtype=torch.float64))
        assert math.isfinite(float(y.detach())) and math.isfinite(float(dy.detach()))
        (y + dy).backward()
        assert tx.lmbda.grad is not None and math.isfinite(float(tx.lmbda.grad))


@pytest.mark.parametrize("lam", [1e-3, 0.5, 1.0, 1.5])
@pytest.mark.parametrize("t", [1e-12, 1e-9, 1e-6])
def test_yeo_johnson_inverse_is_accurate_for_small_inputs(lam, t):
    """The inverse series covers every lmbda once |g * t| is small, so tiny
    inputs do not lose digits to 1 + g * t."""
    from skaters.torch.transforms_shape import YeoJohnson

    for yp, g in ((t, lam), (-t, 2.0 - lam)):
        tx = YeoJohnson(lam)
        a = math.log1p(g * t) / g
        expect = math.copysign(math.expm1(a), yp)
        assert math.isclose(float(tx._inv(torch.tensor(yp, dtype=torch.float64)).detach()), expect, rel_tol=1e-12)
        assert math.isclose(float(tx._dinv(torch.tensor(yp, dtype=torch.float64)).detach()),
                            math.exp(a - math.log1p(g * t)), rel_tol=1e-12)
