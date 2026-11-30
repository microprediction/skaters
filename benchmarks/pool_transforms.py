"""Candidate transforms for laplace's pool that have not been tested yet.

Each is a (forward, inverse_k) pair in the skaters.transform protocol, used
only by the laplace(+...) arms in arm_adapters.py. All are one-step (h=1)
transforms: inverse_k raises for more than one horizon, because the arms run
at h=1 and a multi-step inverse would need its own derivation and synthetic
test (see the exact-synthetic-tests note).

The pool's candidates act as mean forecasters (their spread only sets their
weight), so every transform here changes the conditional mean.

- integrate:   changes -> running level, so a level model (ou_transform) can
               revert the level; the inverse maps the level predictive back
               to a change. Shift-invariant, so the unknown starting level
               does not matter.
- ma1:         MA(1) on changes with a fixed coefficient (overdifferencing,
               or the change-space form of level reversion).
- huber_ema:   EMA whose update clips the residual at c running absolute
               deviations, so one jump does not drag the level.
- setar1:      AR(1) with a separate coefficient for rises and falls,
               each fitted by exponentially forgetting least squares.
- phase_trend_anchor is re-exported from nns_ideas (#113).
"""
from __future__ import annotations

import math

from skaters.dist import Dist



def phase_trend_anchor(*args, **kwargs):
    """nns_ideas.phase_trend_anchor (#113), imported on first use. nns_ideas
    needs numpy and scipy; everything else in this module is pure Python
    (math + skaters), like the package, and must stay importable without them."""
    from nns_ideas import phase_trend_anchor as _f
    return _f(*args, **kwargs)


def _one_step(dists: list[Dist]) -> Dist:
    if len(dists) != 1:
        raise NotImplementedError("pool_transforms are h=1 only")
    return dists[0]


def integrate():
    """y'_t = L_t = sum of y up to t (the inverse of difference).

    Inverse: the inner model predicts L_{t+1}; the change is L_{t+1} - L_t,
    so its Dist is the level Dist shifted by -L_t.
    """

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        level = 0.0 if state is None else state["level"]
        if math.isfinite(y):
            level += y
        return level, {"level": level}

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        return [_one_step(dists).shift(-state["level"])]

    return forward, inverse_k


def ma1(theta: float):
    """x_t = e_t + theta e_{t-1}: forward emits e_t = x_t - theta e_{t-1};
    the one-step mean of x is theta e_t. Invertible for |theta| < 1."""
    assert -1.0 < theta < 1.0

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        e_prev = 0.0 if state is None else state["e"]
        e = y - theta * e_prev
        if not math.isfinite(e):
            e = 0.0
        return e, {"e": e}

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        return [_one_step(dists).shift(theta * state["e"])]

    return forward, inverse_k


def huber_ema(alpha: float = 0.1, c: float = 2.0, beta: float = 0.05):
    """Residual from a level updated with a clipped residual:
    level += alpha * clip(r, -c s, c s), s an EWMA (rate beta) of |r|.
    Like ema_transform, the residual is taken against the prior level."""
    assert 0 < alpha < 1 and c > 0 and 0 < beta < 1

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        if state is None or not math.isfinite(y):
            y0 = y if math.isfinite(y) else (0.0 if state is None else state["level"])
            s = 0.0 if state is None else state["s"]
            return 0.0, {"level": y0, "s": s}
        r = y - state["level"]
        s = state["s"]
        b = c * s if s > 0.0 else abs(r)          # first residual passes unclipped
        level = state["level"] + alpha * max(-b, min(b, r))
        s = abs(r) if s == 0.0 else s + beta * (abs(r) - s)
        return r, {"level": level, "s": s}

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        return [_one_step(dists).shift(state["level"])]

    return forward, inverse_k


def setar1(lam: float = 0.99, ridge: float = 1.0, cap: float = 0.95):
    """Two-regime AR(1) on changes, the regime set by the sign of the last
    change: x_t = phi_r x_{t-1} + e_t with r = (x_{t-1} >= 0). Each phi_r is
    exponentially forgetting least squares, sum(x x_prev) / (sum(x_prev^2) +
    ridge), clipped to [-cap, cap]."""
    assert 0 < lam <= 1 and ridge > 0 and 0 < cap < 1

    def _phi(st: dict, r: int) -> float:
        p = st["sxy"][r] / (st["sxx"][r] + ridge)
        return max(-cap, min(cap, p))

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        if state is None:
            st = {"sxy": [0.0, 0.0], "sxx": [0.0, 0.0], "x": y if math.isfinite(y) else 0.0}
            return 0.0, st
        if not math.isfinite(y):
            return 0.0, state
        xp = state["x"]
        r = 1 if xp >= 0.0 else 0
        resid = y - _phi(state, r) * xp
        sxy, sxx = list(state["sxy"]), list(state["sxx"])
        sxy[r] = lam * sxy[r] + y * xp
        sxx[r] = lam * sxx[r] + xp * xp
        return resid, {"sxy": sxy, "sxx": sxx, "x": y}

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        xp = state["x"]
        return [_one_step(dists).shift(_phi(state, 1 if xp >= 0.0 else 0) * xp)]

    return forward, inverse_k


# ---------------------------------------------------------------------------
# HAR scale transform (Corsi 2009), fitted online by QLIKE or squared error
# (issue #414; Puke and Schweikert, "Coherent Forecasting of Realized
# Volatility", SSRN 5233349). A SCALE transform: it changes the spread, not
# the conditional mean, so it is used OUTSIDE laplace (conjugate(laplace, har))
# rather than as a pool candidate, whose spread only sets its weight.
# ---------------------------------------------------------------------------

def har(windows=(1, 5, 22), loss: str = "qlike", lr: float = 0.01,
        mean_alpha: float = 0.05, slow_alpha: float = 0.01, fmin: float = 0.05):
    """Heterogeneous autoregressive variance standardisation.

    Forward:   y'_t = (y_t - mu_t) / sigma_t,  sigma_t^2 = vbar_t * f_t,
               f_t  = c_0 + sum_j c_j * mean(d^2 over the last windows[j]) / vbar_t
    Inverse:   D -> mu + sigma_{t+1} * D   (h=1)

    d_t = y_t - mu_t is the deviation from an EWMA mean (as in ``garch``), vbar
    a slow, bias-corrected EWMA of d^2. Regressors and target are divided by
    vbar, so the coefficients c are unit-free and the transform is invariant to
    rescaling the data (QLIKE's degree-0 homogeneity, Patton 2011).

    c is learned online by RMSprop on the normalised target r_t = d_t^2 / vbar:
      loss="qlike":  log f + r / f      (QLIKE up to terms free of f; finite at r = 0)
      loss="mse":    (r - f)^2
    The two arms differ ONLY in this loss, the coherence comparison of the
    paper. c stays non-negative (c_0 >= 1e-3) and f >= fmin.

    Everything sigma_t uses is from before y_t: past-only. The first
    observation seeds the mean; until vbar has one update sigma is |d|.
    """
    assert loss in ("qlike", "mse")
    assert all(w >= 1 for w in windows)
    W = max(windows)
    nc = 1 + len(windows)
    c_init = [0.1] + [0.9 / len(windows)] * len(windows)

    def _vb(state):
        u = state["n"] - 1
        if u <= 0:
            return 0.0
        return state["vbar"] / (1.0 - (1.0 - slow_alpha) ** u)

    def _x(state, vb):
        buf = state["buf"]
        x = [1.0]
        for w in windows:
            seg = buf[-w:]
            x.append((sum(seg) / len(seg)) / vb if seg else 1.0)
        return x

    def _f(c, x):
        return max(sum(ci * xi for ci, xi in zip(c, x)), fmin)

    def _sigma(state):
        vb = _vb(state)
        if vb <= 0.0:
            return None
        return math.sqrt(vb * _f(state["c"], _x(state, vb)))

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        if state is None:
            return 0.0, {"mu": y, "vbar": 0.0, "buf": [], "c": list(c_init),
                         "g2": [0.0] * nc, "n": 1}
        dev = y - state["mu"]
        sig = _sigma(state)
        vb = _vb(state)
        if sig is not None and vb > 0.0:
            # learn c from this step's outcome, using the regressors sigma used
            x = _x(state, vb)
            f = _f(state["c"], x)
            r = dev * dev / vb
            dl = (f - r) / (f * f) if loss == "qlike" else 2.0 * (f - r)
            c, g2 = state["c"], state["g2"]
            for i in range(nc):
                g = dl * x[i]
                g2[i] = 0.9 * g2[i] + 0.1 * g * g
                c[i] -= lr * g / math.sqrt(g2[i] + 1e-12)
                c[i] = min(max(c[i], 1e-3 if i == 0 else 0.0), 10.0)
        else:
            sig = abs(dev) if dev != 0.0 else 1.0
        state["mu"] += mean_alpha * dev
        state["vbar"] = (1.0 - slow_alpha) * state["vbar"] + slow_alpha * dev * dev
        state["buf"].append(dev * dev)
        if len(state["buf"]) > W:
            del state["buf"][0]
        state["n"] += 1
        return dev / sig, state

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        d = _one_step(dists)
        sig = _sigma(state)
        if sig is None:
            sig = math.sqrt(state["buf"][-1]) if state["buf"] and state["buf"][-1] > 0 else 1.0
        return [d.affine(sig, state["mu"])]

    return forward, inverse_k


# ---------------------------------------------------------------------------
# Analogue ("orbit") mean transform (2026-11-30). A series that orbits revisits
# its own past in delay coordinates. The forecast of the next value is the
# kernel-weighted mean of what followed the K past moments whose last m values
# were closest to the current last m. "Same phase last cycle" is the special
# case of a clean periodic orbit; no period is supplied. A MEAN transform, so
# it enters laplace's pool, where the trunk weights it by likelihood: on a
# series that does not orbit the neighbours' successors average to noise and
# the candidate earns no weight.
# ---------------------------------------------------------------------------

def analog(m: int = 3, K: int = 8, window: int = 600):
    """Forward:  y'_t = y_t - a_t,  a_t = analogue forecast from y_{<t}
    Inverse:  D -> D + a_{t+1}   (h=1)

    Distances are squared Euclidean on the last m values; the K nearest past
    windows vote with weights exp(-d / (2 * d_K)), d_K the K-th distance, so
    the bandwidth adapts to how closely the orbit has been revisited. Needs
    at least m + K + 1 observations; until then a = 0 (identity).
    """
    assert m >= 1 and K >= 1 and window > m + K

    def _pred(buf):
        n = len(buf)
        if n < m + K + 1:
            return 0.0
        cur = buf[n - m:]
        cands = []
        for s in range(m, n):                        # buf[s-m:s] is a past window, buf[s] its successor
            d = 0.0
            for j in range(m):
                e = buf[s - m + j] - cur[j]
                d += e * e
            cands.append((d, buf[s]))
        cands.sort(key=lambda t: t[0])
        top = cands[:K]
        dk = top[-1][0]
        if dk <= 0.0:
            return sum(v for _, v in top) / len(top)
        wsum = vsum = 0.0
        for d, v in top:
            w = math.exp(-d / (2.0 * dk))
            wsum += w
            vsum += w * v
        return vsum / wsum

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        if state is None:
            state = {"buf": [], "pred": 0.0}
        yp = y - state["pred"]
        buf = state["buf"]
        buf.append(y)
        if len(buf) > window:
            del buf[0]
        state["pred"] = _pred(buf)
        return yp, state

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        return [_one_step(dists).shift(state["pred"])]

    return forward, inverse_k


def analog_lc(m: int = 3, K: int = 8, window: int = 600, level_weight: float = 1.0):
    """Analogue mean transform matching on recent changes AND the level.

    analog() sees only the last m changes, so two moments with the same recent
    moves look alike even if one sits near a ceiling. Here the distance between
    the present and a past moment s is

        sum_j ((y_{t-j} - y_{s-j}) / sd_y)^2  +  level_weight * ((L_t - L_s) / sd_L)^2

    with L the running sum of y (the level up to a constant, which cancels in
    the difference) and sd_y, sd_L the standard deviations of the changes and
    of the level over the window. The forecast of the next CHANGE is the
    kernel-weighted mean of the changes that followed the K nearest moments.
    m=0 matches on the level alone. Same protocol as analog(): h=1, identity
    until m + K + 2 observations.
    """
    assert m >= 0 and K >= 1 and window > m + K + 2 and level_weight >= 0.0

    def _sd(xs):
        n = len(xs)
        mu = sum(xs) / n
        v = sum((x - mu) * (x - mu) for x in xs) / n
        return math.sqrt(v) if v > 0.0 else 1.0

    def _pred(buf, lev):
        n = len(buf)
        if n < m + K + 2:
            return 0.0
        sy, sl = _sd(buf), _sd(lev)
        cands = []
        for s in range(max(m, 1), n):                # moment s-1 is the match point, buf[s] what followed
            d = level_weight * ((lev[n - 1] - lev[s - 1]) / sl) ** 2
            for j in range(m):
                e = (buf[n - 1 - j] - buf[s - 1 - j]) / sy
                d += e * e
            cands.append((d, buf[s]))
        cands.sort(key=lambda t: t[0])
        top = cands[:K]
        dk = top[-1][0]
        if dk <= 0.0:
            return sum(v for _, v in top) / len(top)
        wsum = vsum = 0.0
        for d, v in top:
            w = math.exp(-d / (2.0 * dk))
            wsum += w
            vsum += w * v
        return vsum / wsum

    def forward(y: float, state: dict | None) -> tuple[float, dict]:
        if state is None:
            state = {"buf": [], "lev": [], "level": 0.0, "pred": 0.0}
        yp = y - state["pred"]
        state["level"] += y
        state["buf"].append(y)
        state["lev"].append(state["level"])
        if len(state["buf"]) > window:
            del state["buf"][0]
            del state["lev"][0]
        state["pred"] = _pred(state["buf"], state["lev"])
        return yp, state

    def inverse_k(dists: list[Dist], state: dict) -> list[Dist]:
        return [_one_step(dists).shift(state["pred"])]

    return forward, inverse_k
