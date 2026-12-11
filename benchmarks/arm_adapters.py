"""Zero-shot arm adapters for the week-long study, one registry.

Each adapter takes a one-step *change* series `ch` and returns a list of TEST
per-step predictive `Dist`s over the rolling one-step test window (the last
`fs.TEST` observations, each forecast from a `fs.CTX`-long context ending just
before it), or None if the model is unavailable. Every model's predictive is
turned into the same `Dist` contract (samples -> Gaussian KDE, quantiles ->
an explicit mixture reconstruction), so scores use the canonical
`predictions.py` schema. The canonical runner (`run_arm.py`) walks these
predictives into that per-step store.

Protocol matches foundation_study.py exactly (fixed context window, batched
inference, zero-shot), so laplace re-scored on the identical window is an
apples-to-apples baseline. Each arm runs in its OWN venv (deps conflict); the
registry entry is imported lazily so a venv missing a package still loads.

Attribution (research use): TabPFN "Built with PriorLabs-TabPFN"; legacy TiRex
includes materials developed at NXAI under the NXAI Community License;
TiRex-2 is Apache-2.0; flowstate uses the ibm-research research checkpoint
(arXiv:2508.05287), research-use only. Chronos-2, TTM-R3, TinyCast and
Toto 2.0 are Apache-2.0; Moirai 2.0 weights are CC-BY-NC-4.0, research use
only; Simons code is Apache-2.0 and its weights OpenMDW-1.1 (permissive).
"""
from __future__ import annotations
import hashlib
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import foundation_study as fs           # sample_dist, quantile_dist, CTX, TEST, laplace
from skaters.api import laplace
from skaters.dist import Dist
from predictions import _norm_ppf as _nppf


def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

CTX, TEST = fs.CTX, fs.TEST
LEVELS9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEVICE = os.environ.get("FM_DEVICE", "cpu")

TIREX2_MODEL_ID = "NX-AI/TiRex-2"
# tirex-2 0.5.0 (2026-11-09) loads only config.json + model.safetensors, which
# the repo added after 05e5b26; the weights are unchanged (same model.ckpt LFS
# sha), outputs move by at most 7.6e-4 of the q10-q90 width (kernel rewrite).
TIREX2_MODEL_REVISION = "30788a311699acba7e6393ad9700ea7b7cb9bb2d"

# Timestral (Mistral, released 2026-10-15; issue #282). Package pinned to the
# repository commit in benchmarks/timestral_requirements.lock; each checkpoint
# pinned to its Hugging Face revision so a run cannot silently move.
TIMESTRAL_REPO_COMMIT = "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"
TIMESTRAL_REVISIONS = {
    "5M":   "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f",
    "28M":  "180698bbf5a50dda3516aa6419798437fb03a430",
    "123M": "5a147287addda85f6acd8da3fb8858fe9af7e8f7",
    "209M": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
}
LEVELS21 = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
            0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]

# t0-gamma (The Forecasting Company, released 2026-10-13; issue #287). Package
# tfc-t0>=0.6.0 (older releases load gamma under the wrong conventions), pinned
# in benchmarks/t0_requirements.lock; checkpoint pinned to its HF revision.
# Predicts the same 21 native levels as Timestral.
T0_MODEL_ID = "theforecastingcompany/t0-gamma"
T0_MODEL_REVISION = "e08aee083778f1f32da4974c0a34276776a35c52"
T0_SOURCE_COMMIT = "5896313cf7a5da5e320a9070c2aff0f8fed79747"

# TimeH2O (H2O.ai, released 2026-10-23; issue #298). Weights are gated and
# non-commercial (a Hugging Face token with the licence accepted is needed);
# the inference package h2ofm is Apache-2.0 and pinned in
# benchmarks/timeh2o_requirements.lock. The model is trained on the nine
# deciles only; levels outside 0.1..0.9 would be Gaussian-tail extrapolations
# by the package, so the arms ask for the deciles and reconstruct like the
# other nine-decile models (tight quantile_dist, and the generous nozzle).
TIMEH2O_REVISIONS = {
    "v1":      "c5569904b2a718ca59f4b3f375c42ffeb782f460",   # 108.8M
    "v1-tiny": "3f9561e0d00459d47f76d3b96606115cf6cc827d",   # 5.8M
}

# Kumo Tabular (NVIDIA, released 2026-09-23; issue #294): a tabular in-context
# model used as a forecaster exactly as the pre-registered TabFM study used
# TabFM: the 128-change context arranged as an 8-lag table, refreshed every
# STRIDE test steps, NE ensemble members. The regressor emits 999 quantiles,
# so its density needs no bandwidth inflation; the classifier arm is the
# TabFM clf8 replication (decile bins). Weights nvidia/Kumo-Tabular at the
# revision below (structured-data-models 0.2.1, benchmarks/kumo_requirements.lock).
# CPU only: on Apple MPS the large regressor returned a different median
# (0.21 vs -1.15 on the same block), so the GPU path is not trusted here.
KUMO_MODEL_REVISION = "c5893d418e162b9f841ae179dc767afefff73831"
KUMO_LAGS, KUMO_STRIDE, KUMO_NE = 8, 10, 4
LEVELS99 = [round(k / 100, 2) for k in range(1, 100)]


def fixed_bandwidth_quantile_dist(
    levels,
    quantiles,
    *,
    spacing_multiplier=0.5,
):
    """Reconstruct a ``Dist`` from ordered quantiles with one fixed bandwidth."""
    probabilities = np.asarray(levels, dtype=float).reshape(-1)
    values = np.asarray(quantiles, dtype=float).reshape(-1)
    multiplier = float(spacing_multiplier)
    if probabilities.size < 2 or probabilities.size != values.size:
        raise ValueError("levels and quantiles must have the same length of at least two")
    if not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(values)):
        raise ValueError("levels and quantiles must be finite")
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("spacing_multiplier must be finite and positive")
    order = np.argsort(probabilities)
    probabilities, values = probabilities[order], values[order]
    if probabilities[0] <= 0.0 or probabilities[-1] >= 1.0:
        raise ValueError("quantile levels must lie strictly between zero and one")
    if np.any(np.diff(probabilities) <= 0.0):
        raise ValueError("quantile levels must be strictly increasing")
    if np.any(np.diff(values) < 0.0):
        raise ValueError("quantiles must be nondecreasing")
    components = []
    for index, value in enumerate(values):
        lower = probabilities[index - 1] if index > 0 else 0.0
        upper = probabilities[index + 1] if index < len(values) - 1 else 1.0
        weight = max((upper - lower) / 2.0, 1e-6)
        if index == 0:
            spacing = abs(values[1] - values[0])
        elif index == len(values) - 1:
            spacing = abs(values[-1] - values[-2])
        else:
            spacing = abs(values[index + 1] - values[index - 1]) / 2.0
        components.append((
            weight,
            float(value),
            max(multiplier * float(spacing), 1e-9),
        ))
    return Dist(components)


# ------------------------------------------------------------------ laplace baseline
def laplace_dists(ch, h=1, tails="gpd", nsteps=None):
    """Per-step laplace predictive over the test window (the h-step forecast made
    h observations earlier). Mirrors foundation_study.laplace_scores but returns
    the Dist objects so the canonical store records laplace per step too.
    `tails` is passed through to laplace (``"gaussian"`` = no GPD splice)."""
    f = laplace(h, tails=tails); st = None; queue = []; out = []
    start = len(ch) - (nsteps or TEST)          # nsteps > TEST: calibration steps first (conformal_arms)
    for i, yv in enumerate(ch):
        if len(queue) >= h and i >= start:
            out.append(queue[-h][h - 1])
        d, st = f(yv, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    return out


def _hstep_predictives(xs, h):
    """Run laplace(h) over the series xs and return, for each i, the h-step
    predictive for xs[i] issued after xs[i-h] was observed (None for i < h).

    This is the maturity rule for a horizon-h forecast: the correction applied
    to a forecast issued at time t-h may only use values observed by t-h. With
    h=1 it is laplace(1)'s one-step predictive, as before (#273).
    """
    f = laplace(h); st = None; queue = []; out = []
    for x in xs:
        out.append(queue[-h][h - 1] if len(queue) >= h else None)
        d, st = f(x, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    return out


# ------------------------------------------------------------------ foundation arms
_sundial = None
def sundial_dists(ch, h=1):
    """Sundial (thuml, flow-matching generative head): sample paths -> KDE Dist."""
    global _sundial
    try:
        import torch
        from transformers import AutoModelForCausalLM
        if _sundial is None:
            _sundial = AutoModelForCausalLM.from_pretrained(
                "thuml/sundial-base-128m", trust_remote_code=True).to(DEVICE).eval()
        ctx = fs._ctx_batch(ch if h == 1 else ch[:len(ch) - (h - 1)]).to(DEVICE)
        n_samples = int(os.environ.get("FM_SAMPLES", 30))
        with torch.no_grad():
            out = _sundial.generate(ctx, num_samples=n_samples, max_new_tokens=h)
        s = out[:, :, h - 1].float().cpu().numpy()         # [TEST, n_samples] at horizon h
        return [fs.sample_dist(s[i]) for i in range(len(s))]
    except Exception as e:                                 # noqa: BLE001
        print(f"  sundial failed: {e}", flush=True); return None


_tirex = None
def tirex_dists(ch, h=1, recon=None):
    """TiRex (NX-AI, 35M xLSTM): 9-quantile head -> smoothed-mixture Dist. CPU
    backend='torch' (no CUDA kernel on this box)."""
    global _tirex
    try:
        import torch
        from tirex import load_model
        if _tirex is None:
            _tirex = load_model("NX-AI/TiRex", device=DEVICE, backend="torch")
        ctx = fs._ctx_batch(ch if h == 1 else ch[:len(ch) - (h - 1)])   # [TEST, CTX]
        q, _mean = _tirex.forecast(context=ctx, prediction_length=h,
                                   output_type="numpy")     # q: [TEST, h, 9]
        q = np.asarray(q)[:, h - 1, :]                       # horizon h
        rec = recon or fs.quantile_dist
        return [rec(LEVELS9, q[i]) for i in range(len(q))]
    except Exception as e:                                 # noqa: BLE001
        print(f"  tirex failed: {e}", flush=True); return None


_tirex2 = None
def tirex2_quantiles_from_contexts(
    contexts,
    h=1,
    *,
    model_id=TIREX2_MODEL_ID,
    revision=TIREX2_MODEL_REVISION,
    batch_size=None,
):
    """Return TiRex-2's native q10..q90 forecast at horizon ``h``.

    ``contexts`` is a two-dimensional array with one univariate context per row.
    The checkpoint revision and both test-time augmentations are explicit so
    benchmark runs cannot silently change when upstream defaults move:
    ``tta_sign_flip=False`` (checkpoint default) and ``tta_diff=False``
    (checkpoint default True, a trend detector that differences trending
    inputs; ours are already change series). ``pad_context`` stays at its
    default. No covariates, torch.compile, CUDA graphs or flex attention.
    """
    global _tirex2
    import torch
    from tirex2 import TimeseriesType, load_model

    if h < 1:
        raise ValueError("h must be positive")
    values = np.asarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _tirex2 is None:
        import inspect
        # 0.5.0 switches, stated where the package has them (0.1.1, which the
        # #138 run used, does not)
        extra = {k: False for k in ("use_flex_attention", "compile", "cuda_graphs")
                 if k in inspect.signature(load_model).parameters}
        _tirex2 = load_model(
            model_id,
            device=DEVICE,
            hf_kwargs={"revision": revision},
            **extra,
        )
    configured_levels = np.asarray(_tirex2._quantile_levels(), dtype=float)
    if configured_levels.shape != (9,) or not np.allclose(configured_levels, LEVELS9):
        raise ValueError(f"unexpected TiRex-2 quantile levels: {configured_levels.tolist()}")
    timeseries = [
        TimeseriesType(
            target=torch.from_numpy(row).unsqueeze(0),
            past_covariates=None,
            future_covariates=None,
        )
        for row in values
    ]
    forecasts = _tirex2.forecast(
        timeseries,
        prediction_length=h,
        output_type="numpy",
        batch_size=batch_size or int(os.environ.get("TIREX2_BATCH", "128")),
        tta_sign_flip=False,
        tta_diff=False,
    )
    quantiles = np.stack(
        [np.asarray(forecast, dtype=float)[0, :, h - 1] for forecast in forecasts]
    )
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected TiRex-2 forecast shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("TiRex-2 produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("TiRex-2 produced crossing quantiles")
    return quantiles


_QMEMO = {}
def _memo_quantiles(tag, contexts, h, fn):
    """One forward pass per (model, horizon, window): the tight and wide arms of
    a model run back to back on each series and share it."""
    v = np.ascontiguousarray(contexts, dtype=np.float32)
    key = (tag, h, hashlib.sha1(v.tobytes()).hexdigest())
    if key not in _QMEMO:
        _QMEMO.clear()
        _QMEMO[key] = fn()
    return _QMEMO[key]


# ---- multi-lead adapters: one K-step request per origin, every lead read from it ----
# The per-lead arms (make_registry(h)) ask a model for h steps and keep step h, one
# run per lead. A trader acting on leads 1..K asks once for K steps. The two agree
# only if the model is self-consistent across requested horizons; laplace(k) is not
# by construction (multi-scale at k > 1, k-dependent warm-up and tail thresholds).
# Target t (the last TEST positions of ch) at lead j is forecast from the context
# ending at t - j, as in the per-lead arms. The contexts ending at the TEST + K - 1
# positions n-TEST-K+1 .. n-1 cover every (target, lead); lead j of target i is row
# i - j + K of that batch, step j.
def _check_all_steps(name, full, n, h, levels):
    full = np.asarray(full, dtype=float)
    if full.shape != (n, h, len(levels)):
        raise ValueError(f"unexpected {name} all-steps shape {full.shape}")
    if not np.all(np.isfinite(full)):
        raise ValueError(f"{name} produced nonfinite quantiles")
    if np.any(np.diff(full, axis=2) < 0.0):
        raise ValueError(f"{name} produced crossing quantiles")
    return full


def _multilead_contexts(ch, K):
    """Contexts ending at each of the TEST + K - 1 origins that serve leads 1..K."""
    old = fs.TEST
    try:
        fs.TEST = TEST + K - 1
        return np.asarray(fs._ctx_batch(ch), dtype=np.float32)
    finally:
        fs.TEST = old


def multilead_from_full(full, K):
    """Split an (TEST + K - 1, K, levels) all-steps array into {lead j: (TEST, levels)}."""
    full = np.asarray(full)
    if full.shape[0] != TEST + K - 1 or full.shape[1] != K:
        raise ValueError(f"all-steps array {full.shape} does not cover TEST={TEST}, K={K}")
    return {j: full[np.arange(TEST) - j + K, j - 1, :] for j in range(1, K + 1)}


def multilead_quantile_dists(ch, K, qfn, levels, recon):
    """{lead j: list of TEST Dists} from one K-step request per origin. ``qfn(contexts, K)``
    returns the model's (n, K, levels) all-steps quantiles; ``recon(levels, row)`` is the
    same reconstruction the per-lead arm uses."""
    full = qfn(_multilead_contexts(ch, K), K)
    return {j: [recon(levels, row) for row in q] for j, q in multilead_from_full(full, K).items()}


def tirex_quantiles_all(contexts, K):
    """TiRex's nine deciles at every step 1..K, shape (n, K, 9): the call tirex_dists makes."""
    global _tirex
    from tirex import load_model
    if _tirex is None:
        _tirex = load_model("NX-AI/TiRex", device=DEVICE, backend="torch")
    import torch
    q, _mean = _tirex.forecast(context=torch.as_tensor(contexts), prediction_length=K, output_type="numpy")
    q = np.asarray(q, dtype=float)
    # tirex_dists passes TiRex's deciles to the reconstruction without a crossing check,
    # so this one-pass twin must not add one (it would reject forecasts the per-lead arm
    # scores); shape and finiteness are still checked.
    if q.shape != (len(contexts), K, len(LEVELS9)):
        raise ValueError(f"unexpected TiRex all-steps shape {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("TiRex produced nonfinite quantiles")
    return q


def laplace_multilead(ch, K, tails="gpd"):
    """{lead j: list of TEST Dists} from ONE laplace(K): lead j of target t is element
    j - 1 of the K predictives laplace(K) issued after observing y[t - j]."""
    f = laplace(K, tails=tails); st = None; issued = []
    for yv in ch:
        d, st = f(yv, st)
        issued.append(d)
    n = len(ch)
    return {j: [issued[t - j][j - 1] for t in range(n - TEST, n)] for j in range(1, K + 1)}


def tirex2_dists(ch, h=1, recon=None):
    """TiRex-2 native quantiles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("tirex2", contexts, h,
                                    lambda: tirex2_quantiles_from_contexts(contexts, h=h))
        return _deciles_to_dists(quantiles, recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  tirex2 failed: {e}", flush=True); return None


_timestral = {}
def timestral_quantiles_from_contexts(contexts, h=1, size="28M", all_steps=False):
    """Timestral's native 21-level quantile forecast at horizon ``h``,
    one row per context: shape ``(n, 21)`` at the levels in ``LEVELS21``.

    Both test-time conveniences are switched off explicitly: symmetric
    averaging (a sign-flip augmentation) and the nonnegativity clip, which
    would truncate the change series this benchmark scores.
    """
    from timestral import TimestralForecaster

    if h < 1:
        raise ValueError("h must be positive")
    if size not in TIMESTRAL_REVISIONS:
        raise ValueError(f"unknown Timestral size {size!r}")
    values = np.asarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if size not in _timestral:
        _timestral[size] = TimestralForecaster.from_pretrained(
            f"mistralai/Timestral-{size}", device=DEVICE,
            revision=TIMESTRAL_REVISIONS[size])
    model = _timestral[size]
    levels = np.asarray(model.forecast(values[:1, None, :], prediction_length=1,
                                       symmetric_averaging=False,
                                       clip_nonnegative=False).quantile_levels, dtype=float)
    if levels.shape != (21,) or not np.allclose(levels, LEVELS21):
        raise ValueError(f"unexpected Timestral quantile levels: {levels.tolist()}")
    batch = int(os.environ.get("TIMESTRAL_BATCH", "64"))
    rows = []
    for i in range(0, len(values), batch):
        fc = model.forecast(values[i:i + batch, None, :], prediction_length=h,
                            symmetric_averaging=False, clip_nonnegative=False)
        q = np.asarray(fc.quantiles, dtype=float)             # (b, 1, h, 21)
        rows.append(q[:, 0, :, :])
    full = np.concatenate(rows, axis=0)                       # (n, h, 21)
    if all_steps:
        return _check_all_steps("Timestral", full, len(values), h, LEVELS21)
    quantiles = full[:, h - 1, :]
    if quantiles.shape != (len(values), len(LEVELS21)):
        raise ValueError(f"unexpected Timestral forecast shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Timestral produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("Timestral produced crossing quantiles")
    return quantiles


_t0 = None
def t0_quantiles_from_contexts(contexts, h=1, symmetric_averaging=False):
    """t0-gamma's native 21-level quantile forecast at horizon ``h``, one row
    per context: shape ``(n, 21)`` at the levels in ``LEVELS21``.

    The direct ``T0Forecaster.predict`` path, with every preprocessing switch
    stated: no nonnegativity clip and no integer snapping (the series are
    signed changes), no cross-series inference, and sign-flip averaging off
    unless the caller asks for it as a named ablation.
    """
    global _t0
    import torch
    from t0 import T0Forecaster

    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)   # torch rejects negative strides
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _t0 is None:
        _t0 = T0Forecaster.from_pretrained(T0_MODEL_ID, revision=T0_MODEL_REVISION)
        _t0 = _t0.to(DEVICE).eval()
    batch = int(os.environ.get("T0_BATCH", "64"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(values), batch):
            fc = _t0.predict(torch.from_numpy(values[i:i + batch]).to(DEVICE), horizon=h,
                             quantile_levels=LEVELS21, trim_leading_missing=True,
                             symmetric_averaging=symmetric_averaging,
                             clip_nonnegative=False, snap_integers=False)
            levels = np.asarray(fc.quantile_levels, dtype=float)
            if levels.shape != (21,) or not np.allclose(levels, LEVELS21):
                raise ValueError(f"unexpected t0 quantile levels: {levels.tolist()}")
            q = np.asarray(fc.quantiles.float().cpu().numpy() if hasattr(fc.quantiles, "cpu")
                           else fc.quantiles, dtype=float)              # (b, h, 21)
            rows.append(q[:, h - 1, :])
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS21)):
        raise ValueError(f"unexpected t0 forecast shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("t0 produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("t0 produced crossing quantiles")
    return quantiles


def t0_dists(ch, h=1, levels="q21", symmetric_averaging=False):
    """t0-gamma native quantiles reconstructed as benchmark ``Dist`` objects,
    on all 21 levels (``"q21"``) or the nine-decile subset (``"q9"``), through
    the same fixed-bandwidth reconstruction as TiRex-2 and Timestral."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = t0_quantiles_from_contexts(contexts, h=h,
                                               symmetric_averaging=symmetric_averaging)
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        if levels == "q9":
            return [fixed_bandwidth_quantile_dist(
                LEVELS9, row[_Q9_IN_21], spacing_multiplier=spacing
            ) for row in quantiles]
        return [fixed_bandwidth_quantile_dist(
            LEVELS21, row, spacing_multiplier=spacing
        ) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  t0 failed: {e}", flush=True); return None


_kumo = {}
_kumo_memo = {}
def _kumo_model(task, size):
    from sdm.models import KumoTabular
    key = (task, size)
    if key not in _kumo:
        _kumo[key] = KumoTabular(task=task, size=size, device=DEVICE)
    return _kumo[key]


def _kumo_blocks(n):
    start = n - TEST
    for lo in range(start, n, KUMO_STRIDE):
        yield lo, min(lo + KUMO_STRIDE, n)


def kumo_reg_quantiles(ch, h=1, size="large"):
    """Kumo regressor over the test window: ``(TEST, 999)`` native quantiles
    q001..q999 for ch[t], each block's in-context table being the 120 lag
    rows that end before the block (the same arrangement as TabFM clf8)."""
    import torch
    import tabfm_wide_study as tw
    key = (size, h, hashlib.sha1(np.asarray(ch, float).tobytes()).hexdigest())
    if key in _kumo_memo:
        return _kumo_memo[key]
    model = _kumo_model("regression", size)
    n = len(ch); rows = []
    with torch.no_grad():
        for lo, hi in _kumo_blocks(n):
            Xtr, ytr = tw.lag_rows(ch, lo - CTX + KUMO_LAGS + h - 1, lo, KUMO_LAGS, h)
            Xte, _ = tw.lag_rows(ch, lo, hi, KUMO_LAGS, h)
            if np.ptp(ytr) == 0.0:                      # constant context: point mass
                rows.append(np.repeat(float(ytr[0]), 999)[None, :].repeat(hi - lo, axis=0))
                continue
            out = model(x_context=torch.from_numpy(Xtr),
                        y_context=torch.from_numpy(ytr.astype(np.float32))[:, None],
                        x_query=torch.from_numpy(Xte), num_estimators=KUMO_NE)
            df = out.to_pandas()
            q = df[[f"q{k:03d}" for k in range(1, 1000)]].to_numpy(dtype=float)
            rows.append(q)
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (TEST, 999):
        raise ValueError(f"unexpected Kumo quantile shape {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Kumo produced nonfinite quantiles")
    quantiles = np.maximum.accumulate(quantiles, axis=1)   # enforce monotone ordering
    _kumo_memo.clear(); _kumo_memo[key] = quantiles
    return quantiles


def kumo_dists(ch, h=1, size="large", arm="reg(q21)"):
    """Kumo Tabular as a one-step density forecaster.

    ``reg(q21)``: the regressor's native quantiles at the 21 Timestral/t0
    levels through the fixed-bandwidth reconstruction (comparable with the
    other native-21 arms); ``reg(q99)``: the same at every percentile 1..99;
    ``clf8``: the TabFM decile-bin classifier density on the identical table.
    """
    try:
        if arm.startswith("reg"):
            q = kumo_reg_quantiles(ch, h, size)
            levels = LEVELS21 if arm == "reg(q21)" else LEVELS99
            cols = [int(round(p * 1000)) - 1 for p in levels]
            spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
            out = []
            for row in q[:, cols]:
                if np.ptp(row) == 0.0:
                    out.append(Dist([(1.0, float(row[0]), 1e-9)]))
                else:
                    out.append(fixed_bandwidth_quantile_dist(levels, row, spacing_multiplier=spacing))
            return out
        if arm == "clf8":
            import torch
            import tabfm_wide_study as tw
            model = _kumo_model("classification", size)
            n = len(ch); dists = []
            with torch.no_grad():
                for lo, hi in _kumo_blocks(n):
                    Xtr, ytr = tw.lag_rows(ch, lo - CTX + KUMO_LAGS + h - 1, lo, KUMO_LAGS, h)
                    Xte, _ = tw.lag_rows(ch, lo, hi, KUMO_LAGS, h)
                    edges = tw.decile_edges(ytr)
                    if len(edges) < 3:
                        v = float(np.median(ytr))
                        dists += [Dist([(1.0, v, 1e-9)])] * (hi - lo)
                        continue
                    lab = tw.labels_for(edges, ytr).astype(np.int64)
                    out = model(x_context=torch.from_numpy(Xtr),
                                y_context=torch.from_numpy(lab)[:, None],
                                x_query=torch.from_numpy(Xte), num_estimators=KUMO_NE)
                    df = out.to_pandas()
                    probs = np.zeros((hi - lo, len(edges) - 1))
                    for c in df.columns:
                        probs[:, int(c)] = df[c].to_numpy(dtype=float)
                    dists += [tw.bar_dist(edges, row) for row in probs]
            return dists
        raise ValueError(f"unknown Kumo arm {arm!r}")
    except Exception as e:                                 # noqa: BLE001
        print(f"  kumo failed: {e}", flush=True); return None


# Chronos-2 (Amazon; arXiv 2510.15821, 2025-10-17; issue #329). Package
# chronos-forecasting 2.3.1 (Apache-2.0), pinned in
# benchmarks/chronos2_requirements.lock; weights amazon/chronos-2 (Apache-2.0,
# not gated, 120M parameters) pinned to the Hugging Face revision below.
# Encoder-only T5-style model with group attention; native output is the 21
# levels in LEVELS21, read from the checkpoint config. Max context 8192.
CHRONOS2_MODEL_ID = "amazon/chronos-2"
CHRONOS2_MODEL_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"

_chronos2 = None
def chronos2_quantiles_from_contexts(contexts, h=1, batch_size=None, all_steps=False):
    """Chronos-2's native 21-level quantile forecast at horizon ``h``, one row
    per context: shape ``(n, 21)`` at the levels in ``LEVELS21``.

    ``Chronos2Pipeline.predict`` with every switch stated: univariate input
    of shape ``(n, 1, CTX)`` with no covariates, so each row is its own group
    and group attention sees only that series; ``cross_learning=False`` (the
    output does not depend on batch composition); ``context_length`` left at
    the model maximum. The package has no nonnegativity clip, integer
    snapping or sign-flip averaging. Native defaults kept: the model's
    arcsinh instance scaling, and the autoregressive unroll beyond 1024
    steps (never reached here).
    """
    global _chronos2
    import torch
    from chronos import Chronos2Pipeline

    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _chronos2 is None:
        _chronos2 = Chronos2Pipeline.from_pretrained(
            CHRONOS2_MODEL_ID, revision=CHRONOS2_MODEL_REVISION, device_map=DEVICE)
        _chronos2.model.eval()
    levels = np.asarray(_chronos2.quantiles, dtype=float)
    if levels.shape != (21,) or not np.allclose(levels, LEVELS21):
        raise ValueError(f"unexpected Chronos-2 quantile levels: {levels.tolist()}")
    batch = batch_size or int(os.environ.get("CHRONOS2_BATCH", "64"))
    with torch.no_grad():
        forecasts = _chronos2.predict(
            torch.from_numpy(values[:, None, :]), prediction_length=h,
            batch_size=batch, cross_learning=False, limit_prediction_length=False,
        )                                               # list of (1, 21, h)
    if all_steps:                                       # (n, h, 21), crossings sorted as below
        full = np.stack([np.asarray(fc, dtype=float)[0].T for fc in forecasts])
        return _check_all_steps("Chronos-2", np.sort(full, axis=2), len(values), h, LEVELS21)
    quantiles = np.stack(
        [np.asarray(fc, dtype=float)[0, :, h - 1] for fc in forecasts])
    if quantiles.shape != (len(values), len(LEVELS21)):
        raise ValueError(f"unexpected Chronos-2 forecast shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Chronos-2 produced nonfinite quantiles")
    # Chronos-2 does not enforce monotone levels (on 1,093 of 18,000 study
    # series a crossing exceeded 0.1% of the q01..q99 range). Crossings are
    # rearranged by sorting, which never raises pinball loss (Chernozhukov,
    # Fernandez-Val and Galichon 2010); rejecting them dropped those series.
    return np.sort(quantiles, axis=1)


# ---- foundation models fed LEVELS (2026-11-30) ----
# Every arm in the week study is fed the change series, the scoring target.
# The foundation models are built for, and pretrained on, raw level series.
# The "(levels)" arms give the model the same CTX window of the TRUE LEVEL and
# map its level quantiles back to the change: q - last for a differenced
# series, log(q) - log(last) for a log-differenced (strictly positive) one.
# Quantiles commute with a monotone map, so the result is a forecast of the
# same one-step change, reconstructed and scored exactly as the change-fed
# arm. h=1 only.
#
# The levels are the ACTUAL values from the source file, never rebuilt from the
# changes: run_arm sets LEVEL_PATH (the file's levels behind the cached change
# series) and LEVEL_ANCHOR ((last level, is_log), from preds/_levels_<corpus>.jsonl,
# which build_corpus_cache.py CORPUS_LEVELS=1 writes after checking that the file
# reproduces the cached changes). A rebuilt path differs from the file in the last
# float32 digit on 0.1-0.9% of FRED values, which turns a flat series into a
# jittering one. A series without both is not scored.
LEVEL_ANCHOR = None
LEVEL_PATH = None


def _level_ctx_batch(ch):
    """(contexts, last, is_log): the TEST windows of the actual level, each CTX long
    and ending just before its test step, and the level each window ends on."""
    if LEVEL_ANCHOR is None or LEVEL_PATH is None:
        raise ValueError("no actual levels for this series")
    _, is_log = LEVEL_ANCHOR
    n = len(ch)
    if len(LEVEL_PATH) < n + 1:
        raise ValueError("level path shorter than the change series")
    lev = np.asarray(LEVEL_PATH[-n:], dtype=float)        # lev[i] = the level AFTER change i
    start = n - TEST
    ctx = np.stack([lev[t - CTX:t] for t in range(start, n)])
    return ctx, ctx[:, -1].copy(), is_log


def _level_q_to_change(q, last, is_log):
    """Level quantiles -> change quantiles.

    The models run in float32, so a forecast of "no change" comes back as the
    float32 rounding of the last level. The last level is rounded the same way
    before it is subtracted; subtracting the float64 value instead leaves a
    residue of ~1e-8 of the level, and on a series that sits still that puts a
    needle-thin predictive just beside the true change of exactly zero (scored
    -20 nats where the change-fed arm scores +20; found 2026-11-30 on IORB).
    For a log-differenced series a nonpositive level quantile has no log; it is
    floored at 1e-6 of the level."""
    last32 = np.asarray(last, dtype=np.float32).astype(float)
    if not is_log:
        return q - last32[:, None]
    return np.log(np.maximum(q, 1e-6 * last32[:, None])) - np.log(last32)[:, None]


def chronos2_dists(ch, h=1, levels=False):
    """Chronos-2 native 21-level quantiles through the same fixed-bandwidth
    reconstruction as TiRex-2, Timestral and t0."""
    try:
        if levels:
            if h != 1:
                return None
            contexts, last, is_log = _level_ctx_batch(ch)
            quantiles = _level_q_to_change(chronos2_quantiles_from_contexts(contexts, h=1), last, is_log)
        else:
            source = ch if h == 1 else ch[:len(ch) - (h - 1)]
            contexts = fs._ctx_batch(source)
            quantiles = chronos2_quantiles_from_contexts(np.asarray(contexts), h=h)
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(
            LEVELS21, row, spacing_multiplier=spacing
        ) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  chronos2 failed: {e}", flush=True); return None


# Granite TinyTimeMixer R3 (IBM Research, Hugging Face repo created 2026-05-21,
# branch last updated 2026-07-02; issue #329). Apache-2.0 weights, ungated;
# package granite-tsfm 0.3.12, pinned in benchmarks/ttm3_requirements.lock.
# Checkpoints are tied to a native context length, one branch per (context,
# horizon). FM_CTX is 128 and no R3 branch has context 128, so the arm uses
# the nearest that does not exceed it, 90-30-dec-90-r3 (1.48M parameters,
# trend/residual decomposed), and sees the LAST 90 of the 128 context values.
# IBM's get_model would pick 512-30 and zero-pad instead. Multi-quantile head
# on the nine deciles, monotone by construction.
TTM3_MODEL_ID = "ibm-granite/granite-timeseries-ttm-r3"
TTM3_BRANCH = "90-30-dec-90-r3"
TTM3_MODEL_REVISION = "417bfc83545095031c2a002ddfe73ac6b700ea1a"   # head of TTM3_BRANCH
TTM3_CONTEXT = 90

_ttm3 = None
_ttm3_memo = {}
def ttm3_quantiles_from_contexts(contexts, h=1):
    """Granite TTM-R3's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    Loaded directly as ``TinyTimeMixerForDecomposedPrediction`` at the pinned
    revision (not through ``get_model``, whose branch selection could move).
    Each row is truncated to its last ``TTM3_CONTEXT`` values. Univariate,
    no exogenous or static inputs, no frequency token, no fine-tuning. The
    model's own defaults are kept: per-series ``std`` scaling and the
    checkpoint's ``combine_quantiles_via_variance=True`` join of the trend
    and residual heads. The forward pass has no nonnegativity clip, integer
    snapping or sign-flip averaging. ``h`` must be <= 30.
    """
    global _ttm3
    import torch
    from tsfm_public.models.tinytimemixer import TinyTimeMixerForDecomposedPrediction

    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < TTM3_CONTEXT:
        raise ValueError(f"contexts must be two-dimensional with at least {TTM3_CONTEXT} columns")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    values = np.ascontiguousarray(values[:, -TTM3_CONTEXT:])
    key = (h, len(values), hashlib.sha1(values.tobytes()).hexdigest())
    if key in _ttm3_memo:
        return _ttm3_memo[key]
    if _ttm3 is None:
        _ttm3 = TinyTimeMixerForDecomposedPrediction.from_pretrained(
            TTM3_MODEL_ID, revision=TTM3_MODEL_REVISION).to(DEVICE).eval()
    cfg = _ttm3.config
    if cfg.context_length != TTM3_CONTEXT or cfg.num_input_channels != 1:
        raise ValueError(f"unexpected TTM-R3 config: context {cfg.context_length}, "
                         f"channels {cfg.num_input_channels}")
    if not cfg.multi_quantile_head or not np.allclose(cfg.quantile_levels, LEVELS9):
        raise ValueError(f"unexpected TTM-R3 quantile levels: {cfg.quantile_levels}")
    if h > cfg.prediction_length:
        raise ValueError(f"h={h} exceeds the checkpoint's prediction length {cfg.prediction_length}")
    batch = int(os.environ.get("TTM3_BATCH", "256"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(values), batch):
            x = torch.from_numpy(values[i:i + batch]).unsqueeze(-1).to(DEVICE)   # (b, 90, 1)
            out = _ttm3(past_values=x, return_loss=False, return_dict=True)
            q = out.quantile_outputs.float().cpu().numpy()                     # (b, 9, 30, 1)
            if q.shape[1:] != (len(LEVELS9), cfg.prediction_length, 1):
                raise ValueError(f"unexpected TTM-R3 forecast shape {q.shape}")
            rows.append(q[:, :, h - 1, 0])
    quantiles = np.concatenate(rows, axis=0).astype(float)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected TTM-R3 quantile shape {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("TTM-R3 produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("TTM-R3 produced crossing quantiles")
    _ttm3_memo.clear(); _ttm3_memo[key] = quantiles
    return quantiles


def ttm3_dists(ch, h=1, recon=None):
    """Granite TTM-R3 native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        return _deciles_to_dists(ttm3_quantiles_from_contexts(contexts, h=h), recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  ttm3 failed: {e}", flush=True); return None


# Moirai 2.0 (Salesforce AI Research; weights released 2025-08-06, paper
# arXiv:2511.11698; issue #329). Decoder-only, nine-decile quantile head.
# Weights CC-BY-NC-4.0 ("for research purposes only"), not gated; package
# uni2ts 2.0.0 (Apache-2.0), pinned in benchmarks/moirai2_requirements.lock.
# Only R-small (11.4M) is public; the paper's base and large are unreleased.
# CONTAMINATION: pretraining includes GIFT-Eval Pretrain, which contains the
# Monash fred_md dataset (107 FRED-MD monthly series), and the GIFT-Eval train
# split (all six M4 frequencies). Monthly FRED cells score series the model
# has seen; disclose and stratify.
MOIRAI2_MODEL_ID = "Salesforce/moirai-2.0-R-{size}"
MOIRAI2_REVISIONS = {
    "small": "30f43ff08c8494f4943ae1521e9d4e94a0fbb389",   # weights unchanged since 2025-08-06
}

_moirai2 = {}
_moirai2_memo = {}
def moirai2_quantiles_from_contexts(contexts, h=1, size="small"):
    """Moirai 2.0's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    ``Moirai2Forecast.predict`` with ``context_length`` equal to the context
    width, ``target_dim=1`` and no dynamic features (univariate, each row an
    independent sample). uni2ts has no nonnegativity clip, integer snapping or
    test-time augmentation for Moirai 2.0. The model's own causal instance
    scaling is left at its default; dropout is 0 at inference. For ``h <= 64``
    one forward pass emits the deciles directly. Nonfinite input is rejected
    rather than mean-imputed by the package. One forward pass per (size,
    horizon, window) is memoised.
    """
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    if h < 1:
        raise ValueError("h must be positive")
    if size not in MOIRAI2_REVISIONS:
        raise ValueError(f"unknown Moirai 2.0 size {size!r}")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    key = (size, h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _moirai2_memo:
        return _moirai2_memo[key]
    if size not in _moirai2:
        _moirai2[size] = Moirai2Module.from_pretrained(
            MOIRAI2_MODEL_ID.format(size=size), revision=MOIRAI2_REVISIONS[size])
    module = _moirai2[size]
    levels = np.asarray(module.quantile_levels, dtype=float)
    if levels.shape != (9,) or not np.allclose(levels, LEVELS9):
        raise ValueError(f"unexpected Moirai 2.0 quantile levels: {levels.tolist()}")
    model = Moirai2Forecast(
        module=module, prediction_length=h, context_length=values.shape[1],
        target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
    ).to(DEVICE).eval()
    batch = int(os.environ.get("MOIRAI2_BATCH", "128"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(values), batch):
            q = np.asarray(model.predict([row for row in values[i:i + batch]]),
                           dtype=float)                           # (b, 9, h)
            if q.shape != (min(batch, len(values) - i), len(LEVELS9), h):
                raise ValueError(f"unexpected Moirai 2.0 forecast shape {q.shape}")
            rows.append(q[:, :, h - 1])
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected Moirai 2.0 quantile shape {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Moirai 2.0 produced nonfinite quantiles")
    # Moirai 2.0 does not enforce monotone deciles; crossings are rearranged
    # by sorting (never raises pinball loss), as for Chronos-2
    quantiles = np.sort(quantiles, axis=1)
    _moirai2_memo.clear(); _moirai2_memo[key] = quantiles
    return quantiles


def _deciles_to_dists(quantiles, recon=None):
    """Nine native deciles per row as Dists: the TiRex-2 fixed-bandwidth
    reconstruction by default, or ``recon`` such as ``nozzles.nozzle_wide``."""
    if recon is not None:
        return [recon(LEVELS9, row) for row in quantiles]
    spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
    return [fixed_bandwidth_quantile_dist(LEVELS9, row, spacing_multiplier=spacing)
            for row in quantiles]


def moirai2_dists(ch, h=1, size="small", recon=None):
    """Moirai 2.0 native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        return _deciles_to_dists(moirai2_quantiles_from_contexts(contexts, h=h, size=size), recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  moirai2 failed: {e}", flush=True); return None


# ---- native-density arms: the log score is the model's own density -----------
# Models whose head is a parametric distribution (Moirai 1.x and Moirai-MoE: a
# Student-t / normal / negative-binomial / log-normal mixture; Lag-Llama: a
# Student-t; Toto 1.0: a Student-t mixture) are scored by that density at the
# realised value, with no reconstruction. Quantiles and CRPS come from draws of
# the same distribution (NATIVE_SAMPLES, default 300; the log score does not depend on it).
NATIVE_SAMPLES = int(os.environ.get("NATIVE_SAMPLES", "300"))


class NativeDensity:
    """One step's predictive: the model's log density at the realised ``y`` plus draws.
    ``logpdf`` answers only at ``y`` (the store asks for nothing else)."""

    def __init__(self, y, logpdf, samples):
        self.y, self.lp = float(y), float(logpdf)
        self.s = np.sort(np.asarray(samples, float))
        self.mean, self.std = float(self.s.mean()), float(self.s.std())

    def quantile(self, p):
        return float(np.quantile(self.s, p))

    def logpdf(self, v):
        if abs(float(v) - self.y) > 1e-9 * max(1.0, abs(self.y)):
            raise ValueError("NativeDensity holds the log density at the realised value only")
        return self.lp

    def crps(self, v):
        s, n = self.s, len(self.s)
        spread = 2.0 * np.sum((2.0 * np.arange(1, n + 1) - n - 1) * s) / (n * (n - 1))   # unbiased E|X - X'|
        return float(np.mean(np.abs(s - float(v))) - 0.5 * spread)


MOIRAI1_REVISIONS = {"moirai-1.0-R-small": "f5bd5d01f0d67de856107d43abdd637380aae0a3",
                     "moirai-1.1-R-small": "0c24ab99db2c1a70ea2a0fc03bf113329772ac64",
                     "moirai-moe-1.0-R-small": "deabb2c17d2b5c5a1c13d522473beb29ff354c3f",
                     "moirai-moe-1.0-R-base": "af123c57cfb02858c599d4e7701dd619a0fc53c0"}
_moirai1 = {}


def moirai1_native(ch, name="moirai-1.1-R-small"):
    """Moirai 1.x (masked encoder; patch size chosen per series by the vendor's
    "auto" rule, the lowest loss on the last step of the context) or Moirai-MoE
    (decoder; patch 16), one step ahead from a CTX context, scored by the model's
    own mixture density. CC-BY-NC-4.0 weights pinned in MOIRAI1_REVISIONS."""
    try:
        import torch
        moe = name.startswith("moirai-moe")
        if moe:
            from uni2ts.model.moirai_moe import MoiraiMoEForecast as F, MoiraiMoEModule as M
        else:
            from uni2ts.model.moirai import MoiraiForecast as F, MoiraiModule as M
        if name not in _moirai1:
            _moirai1[name] = M.from_pretrained(f"Salesforce/{name}", revision=MOIRAI1_REVISIONS[name]).eval()
        module = _moirai1[name]
        n = len(ch); start = n - TEST
        y = np.asarray(ch[start:], float)
        past = torch.tensor(np.stack([ch[t - CTX - 1:t] for t in range(start, n)]), dtype=torch.float32)
        past = past.unsqueeze(-1)                                   # [B, CTX+1, 1]
        obs = torch.ones_like(past, dtype=torch.bool)
        pad = torch.zeros(past.shape[:2], dtype=torch.bool)
        model = F(module=module, prediction_length=1, context_length=CTX,
                  patch_size=16 if moe else "auto", num_samples=NATIVE_SAMPLES, target_dim=1,
                  feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        ctx, octx, pctx = past[:, -CTX:], obs[:, -CTX:], pad[:, -CTX:]
        yt = torch.tensor(y, dtype=torch.float32)
        with torch.no_grad():
            if moe:
                (target, omask, sid, tid, vid, pmask) = model._convert(16, ctx, octx, pctx)
                distr = module(target, omask, sid, tid, vid, pmask, torch.ones_like(tid) * 16)
                cand = [(distr, model.context_token_length(16) - 1)]   # the last context token predicts the next patch
                pick = torch.zeros(len(y), dtype=torch.long)
            else:
                cand, losses = [], []
                for p in module.patch_sizes:
                    losses.append(model._val_loss(patch_size=p, target=past, observed_target=obs, is_pad=pad))
                    cand.append((model._get_distr(p, ctx, octx, pctx), model.context_token_length(p)))
                pick = torch.stack(losses).argmin(dim=0)
            lps, draws = [], []
            for distr, at in cand:
                draw = distr.sample(torch.Size((NATIVE_SAMPLES,)))      # [S, B, seq, patch]
                val = torch.zeros_like(draw[0])
                val[:, at, 0] = yt
                lps.append(distr.log_prob(val)[:, at, 0])
                draws.append(draw[:, :, at, 0])
            rows = torch.arange(len(y))
            lp = torch.stack(lps)[pick, rows].double().numpy()
            sm = torch.stack(draws)[pick, :, rows].double().numpy()      # [B, S]
        if not (np.all(np.isfinite(lp)) and np.all(np.isfinite(sm))):
            raise ValueError(f"{name} produced a nonfinite density or draw")
        return [NativeDensity(y[i], lp[i], sm[i]) for i in range(len(y))]
    except Exception as e:                                 # noqa: BLE001
        print(f"  {name} failed: {e}", flush=True); return None


# Lag-Llama (Rasul et al. 2023; Apache-2.0), source pinned in lagllama_requirements.lock,
# weights pinned below. Decoder-only with lagged inputs (lags up to 1,092 steps) and a
# Student-t head, so the score is that t density. Run as its README directs for a longer
# context: context_length=CTX with linear RoPE scaling by (CTX + 1) / 32. The checkpoint
# expects calendar features; the cache holds changes without dates, so each window gets a
# regular calendar at the panel's frequency (D, W, M or H) ending on a fixed date. History
# shorter than CTX + 1,092 is left-padded and marked unobserved, as the gluonts pipeline does.
LAGLLAMA_REVISION = "72dcfc29da106acfe38250a60f4ae29d1e56a3d9"
_LAGLLAMA_FREQ = {"daily": "D", "weekly": "W", "monthly": "M", "m4-hourly": "H", "hourly-mix": "H", "daily-fiscal": "D"}
_lagllama = {}


def lagllama_native(ch):
    try:
        import pandas as pd
        import torch
        from gluonts.time_feature import time_features_from_frequency_str
        if "m" not in _lagllama:
            from huggingface_hub import hf_hub_download
            from lag_llama.gluon.estimator import LagLlamaEstimator
            path = hf_hub_download("time-series-foundation-models/Lag-Llama", "lag-llama.ckpt",
                                   revision=LAGLLAMA_REVISION)
            a = torch.load(path, map_location="cpu", weights_only=False)["hyper_parameters"]["model_kwargs"]
            est = LagLlamaEstimator(
                ckpt_path=path, prediction_length=1, context_length=CTX, input_size=a["input_size"],
                n_layer=a["n_layer"], n_embd_per_head=a["n_embd_per_head"], n_head=a["n_head"],
                scaling=a["scaling"], time_feat=a["time_feat"],
                rope_scaling={"type": "linear", "factor": max(1.0, (CTX + 1) / a["context_length"])},
                batch_size=TEST, num_parallel_samples=NATIVE_SAMPLES, device=torch.device("cpu"))
            lm = est.create_lightning_module().eval()
            _lagllama["m"] = lm.model
            _lagllama["L"] = CTX + max(lm.model.lags_seq)
        model, L = _lagllama["m"], _lagllama["L"]
        arm = os.environ.get("ARM_CORPUS", "daily")
        freq = _LAGLLAMA_FREQ.get(arm) or _LAGLLAMA_FREQ.get(arm.split("-")[0], "D")   # daily-* panels: business days
        idx = pd.period_range(end=pd.Period("2020-12-31", freq=freq), periods=L + 1, freq=freq)
        tf = np.vstack([f(idx) for f in time_features_from_frequency_str("S")]).T.astype(np.float32)   # [L+1, F]
        n = len(ch); start = n - TEST
        y = np.asarray(ch[start:], float)
        past = np.zeros((TEST, L), np.float32); obs = np.zeros((TEST, L), np.float32)
        for i, t in enumerate(range(start, n)):
            h = np.asarray(ch[max(0, t - L):t], np.float32)
            past[i, L - len(h):] = h; obs[i, L - len(h):] = 1.0
        ptf = torch.tensor(np.broadcast_to(tf[:L], (TEST, L, tf.shape[1])).copy())
        ftf = torch.tensor(np.broadcast_to(tf[L:], (TEST, 1, tf.shape[1])).copy())
        with torch.no_grad():
            params, loc, scale = model(past_target=torch.tensor(past), past_observed_values=torch.tensor(obs),
                                       past_time_feat=ptf, future_time_feat=ftf)
            distr = model.distr_output.distribution([p[:, -1:] for p in params], loc, scale)
            lp = distr.log_prob(torch.tensor(y, dtype=torch.float32).unsqueeze(-1))[:, 0].double().numpy()
            sm = distr.sample(torch.Size((NATIVE_SAMPLES,)))[:, :, 0].T.double().numpy()   # [B, S]
        if not (np.all(np.isfinite(lp)) and np.all(np.isfinite(sm))):
            raise ValueError("Lag-Llama produced a nonfinite density or draw")
        return [NativeDensity(y[i], lp[i], sm[i]) for i in range(TEST)]
    except Exception as e:                                 # noqa: BLE001
        print(f"  lag-llama failed: {e}", flush=True); return None


# Toto-Open-Base-1.0 (Datadog; Apache-2.0; 151M), toto-ts 0.2.0 pinned in
# toto1_requirements.lock. Decoder over 64-step patches with a Student-t mixture head,
# so the score is that mixture's density. One forward pass on a CTX context (a whole
# number of patches); the output at the last patch is the predictive for the next
# patch, and its first position is the next step. Scaling as the vendor's forecaster
# does it (scaling_prefix_length = the context length).
TOTO1_REVISION = "0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5"
_toto1 = {}


def toto1_native(ch):
    try:
        import torch
        from toto.inference.forecaster import TotoForecaster
        if "m" not in _toto1:
            from toto.model.toto import Toto
            _toto1["m"] = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0", revision=TOTO1_REVISION).eval()
        bb = _toto1["m"].model
        p = int(bb.patch_embed.stride)
        if CTX % p:
            raise ValueError(f"context {CTX} is not a whole number of {p}-step patches")
        n = len(ch); start = n - TEST
        y = np.asarray(ch[start:], float)
        x = torch.tensor(np.stack([ch[t - CTX:t] for t in range(start, n)]), dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            base, loc, scale = bb(inputs=x, input_padding_mask=torch.ones_like(x, dtype=torch.bool),
                                  id_mask=torch.zeros_like(x), kv_cache=None, scaling_prefix_length=CTX)
            distr = TotoForecaster.create_affine_transformed(base, loc, scale)
            val = torch.zeros_like(distr.mean)
            val[:, 0, -p] = torch.tensor(y, dtype=torch.float32)
            lp = distr.log_prob(val)[:, 0, -p].double().numpy()
            sm = distr.sample(torch.Size((NATIVE_SAMPLES,)))[:, :, 0, -p].T.double().numpy()   # [B, S]
        if not (np.all(np.isfinite(lp)) and np.all(np.isfinite(sm))):
            raise ValueError("Toto 1.0 produced a nonfinite density or draw")
        return [NativeDensity(y[i], lp[i], sm[i]) for i in range(TEST)]
    except Exception as e:                                 # noqa: BLE001
        print(f"  toto1 failed: {e}", flush=True); return None


# TinyCast (RAWS Labs; weights on the Hub 2026-07-27, arXiv:2608.15767
# submitted 2026-08-16; issue #329). 146,505 parameters, attention-free:
# dilated causal Conv1d encoder, a periodogram phase prior, nine-decile
# decoder, context 2048 (shorter contexts are left-padded with their first
# value by the package). Apache-2.0 code and weights, not gated. Package
# installed from github.com/raws-labs/tinycast at TINYCAST_SOURCE_COMMIT (no
# PyPI release), pinned in benchmarks/tinycast_requirements.lock. Pretrained
# on GIFT-Eval-Pretrain + KernelSynth + synthetic shards, with datasets that
# overlap the GIFT-Eval and Chronos-ZS test sets removed (exclusion list not
# published).
TINYCAST_MODEL_ID = "raws-labs/tinycast"
TINYCAST_MODEL_REVISION = "9635a27b66a73fedd6e88120c72c7f91427d216e"
TINYCAST_SOURCE_COMMIT = "628c0bec8425240d5f12155add1d1d5bc2d92471"

_tinycast = {}
_tinycast_memo = {}
def tinycast_quantiles_from_contexts(contexts, h=1, force_flip_invariance=False):
    """TinyCast's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    The package's ``TinyCastPredictor.predict`` path, every switch stated:
    ``force_flip_invariance=False`` (the predictor default; the published
    GIFT-Eval numbers turn this sign-flip averaging on, so it is a named
    ablation here), ``downsample_factor=1`` (no period-alignment
    downsampling), ``freq=None, domain=None`` (seasonal scale factor 1.0),
    ``single_shot=False`` and ``adaptive_ar_rollout=False`` (the deployed
    48-step rollout). ``TINYCAST_INT8`` and ``TINYCAST_TILT_K`` must be unset.
    No nonnegativity clip or integer snapping; the trained normalised-output
    clamp is left in place. ``predict`` sorts the nine outputs. One forward
    pass per (horizon, window) is memoised.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from tinycast import TinyCastPredictor

    if h < 1:
        raise ValueError("h must be positive")
    for var in ("TINYCAST_INT8", "TINYCAST_TILT_K"):
        if os.environ.get(var, "").strip() not in ("", "0"):
            raise ValueError(f"{var} is set; it alters TinyCast's output")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    key = (h, bool(force_flip_invariance), fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _tinycast_memo:
        return _tinycast_memo[key]
    batch = int(os.environ.get("TINYCAST_BATCH", "64"))
    pkey = (h, bool(force_flip_invariance), batch)
    if pkey not in _tinycast:
        hf_hub_download(TINYCAST_MODEL_ID, "config.json", revision=TINYCAST_MODEL_REVISION)
        st = hf_hub_download(TINYCAST_MODEL_ID, "model.safetensors",
                             revision=TINYCAST_MODEL_REVISION)
        _tinycast[pkey] = TinyCastPredictor(
            prediction_length=h, checkpoint_path=st, device=DEVICE,
            batch_size=batch, downsample_factor=1,
            force_flip_invariance=bool(force_flip_invariance),
            freq=None, domain=None, single_shot=False, adaptive_ar_rollout=False)
    pred = _tinycast[pkey]
    levels = np.asarray(pred.quantiles, dtype=float)
    if levels.shape != (9,) or not np.allclose(levels, LEVELS9):
        raise ValueError(f"unexpected TinyCast quantile levels: {levels.tolist()}")
    start = pd.Period("2000-01-01", freq="D")              # unused by the model
    fcs = pred.predict([{"target": row, "start": start} for row in values],
                       use_bf16_if_available=False)
    rows = []
    for fc in fcs:
        q = np.asarray(fc.forecast_array, dtype=float)       # (9, h)
        if q.shape != (len(LEVELS9), h):
            raise ValueError(f"unexpected TinyCast forecast shape {q.shape}")
        rows.append(q[:, h - 1])
    quantiles = np.stack(rows)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected TinyCast quantile shape {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("TinyCast produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("TinyCast produced crossing quantiles")
    _tinycast_memo.clear(); _tinycast_memo[key] = quantiles
    return quantiles


def tinycast_dists(ch, h=1, force_flip_invariance=False, recon=None):
    """TinyCast native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        return _deciles_to_dists(tinycast_quantiles_from_contexts(
            contexts, h=h, force_flip_invariance=force_flip_invariance), recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  tinycast failed: {e}", flush=True); return None


# Toto 2.0 (Datadog, released 2026-05-14, arXiv:2605.20119; issue #329).
# Apache-2.0 code and weights, not gated. Package toto-2 2.0.0 from
# github.com/DataDog/toto (subdirectory toto2) at TOTO2_REPO_COMMIT, pinned in
# benchmarks/toto2_requirements.lock; each checkpoint pinned to its Hugging
# Face revision. Base checkpoints are trained on Datadog observability metrics
# and synthetic series only, with no public forecasting data (the
# GIFT-Eval-finetuned 2.5B-FT is not used). Native output: nine deciles.
TOTO2_REPO_COMMIT = "1d3e1c97ccf615016d38fe910602c905ae31fbb7"
TOTO2_REVISIONS = {
    "4m":   "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9",   # 4.1M
    "22m":  "685e4ae3e2be8d8998025e53dd98e7fdcb296a89",   # 21.9M
    "313m": "a7bab288f5e95f8606f8306f86659357e1c001ef",   # 312.7M
    "1B":   "1604e1a5242884fb9848f88c4ced14f4dc62d9d3",   # 1.04B
    "2.5B": "51a2812bbe449437c01b79c0e425ed578f335f5b",   # 2.45B
}

_toto2 = {}
def toto2_quantiles_from_contexts(contexts, h=1, size="22m"):
    """Toto 2.0's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    Direct ``Toto2Model.forecast`` path, one variate per series, no
    covariates, no cross-series attention. Every switch stated:
    ``quantile_real_cap_k=0`` (the direct-API default; the GluonTS wrapper's
    clip at 1e4 scales is left off); ``scaler_fallback_min_obs=0`` (a no-op
    on fully observed contexts); ``decode_block_size=768`` (model-card value,
    no effect for h <= 32); ``has_missing_values`` only when the context is
    left-padded to a multiple of the 32-step patch (padding masked). The
    model has no nonnegativity clip, integer snapping or sign-flip; its own
    post-processing sorts the nine quantiles.
    """
    import torch
    from toto2 import Toto2Model

    if h < 1:
        raise ValueError("h must be positive")
    if size not in TOTO2_REVISIONS:
        raise ValueError(f"unknown Toto 2.0 size {size!r}")
    values = np.asarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if size not in _toto2:
        _toto2[size] = Toto2Model.from_pretrained(
            f"Datadog/Toto-2.0-{size}", revision=TOTO2_REVISIONS[size],
            map_location=DEVICE).to(DEVICE).eval()
    model = _toto2[size]
    knots = np.asarray(model.output_head.knots, dtype=float)
    if knots.shape != (9,) or not np.allclose(knots, LEVELS9):
        raise ValueError(f"unexpected Toto 2.0 quantile levels: {knots.tolist()}")
    patch = int(model.config.patch_size)
    pad = (-values.shape[1]) % patch
    batch = int(os.environ.get("TOTO2_BATCH", "64"))
    rows = []
    for i in range(0, len(values), batch):
        x = torch.from_numpy(values[i:i + batch]).to(DEVICE)[:, None, :]   # (b, 1, ctx)
        mask = torch.ones_like(x, dtype=torch.bool)
        if pad:
            x = torch.nn.functional.pad(x, (pad, 0))
            mask = torch.nn.functional.pad(mask, (pad, 0), value=False)
        ids = torch.zeros(x.shape[0], 1, dtype=torch.long, device=DEVICE)
        q = model.forecast(
            {"target": x, "target_mask": mask, "series_ids": ids},
            horizon=h, decode_block_size=768, has_missing_values=bool(pad),
            scaler_fallback_min_obs=0, quantile_real_cap_k=0.0,
        )                                                    # (9, b, 1, h)
        q = q.float().cpu().numpy()
        if q.shape != (9, x.shape[0], 1, h):
            raise ValueError(f"unexpected Toto 2.0 forecast shape {q.shape}")
        rows.append(q[:, :, 0, h - 1].T.astype(float))
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected Toto 2.0 quantile shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Toto 2.0 produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("Toto 2.0 produced crossing quantiles")
    return quantiles


def toto2_dists(ch, h=1, size="22m", recon=None):
    """Toto 2.0 native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles(f"toto2-{size}", contexts, h,
                                    lambda: toto2_quantiles_from_contexts(contexts, h=h, size=size))
        return _deciles_to_dists(quantiles, recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  toto2 failed: {e}", flush=True); return None


# Simons (Abel AI Lab; Hugging Face repos created 2026-10-29, code released
# 2026-11-11 as simons 0.1.0, dataset 2026-11-09; issue #329, second batch). Code Apache-2.0
# (github.com/Abel-ai-lab/Simons, pinned at SIMONS_SOURCE_COMMIT = simons 0.1.1
# in benchmarks/simons_requirements.lock, .venv-simons); weights OpenMDW-1.1,
# not gated (permissive: use, modification, redistribution, commercial use;
# outputs unrestricted). Four sizes, each pinned to its Hugging Face revision.
# Patch-32 causal transformer plus a cross-variate layer; native output the
# nine deciles; context 16,384 (25M, 60M) or 32,768 (178M, 297M), so the
# 128-step harness context is left-padded with NaN by the package. Pretrained
# on synthetic series plus real data; the public part is released as
# abel-lab/Simons-Pretrain (no FRED, fred_md or M4 in it; Monash copies of
# traffic_hourly, pedestrian counts, wind farms, NN5, CIF 2016 and M1 are in),
# with fev-bench, GIFT-Eval and TIME test overlaps removed. 34% of the real
# tokens are private (111 sources, incl. 15 multivariate economics/finance
# sources = 7.6% of real tokens) and cannot be checked.
SIMONS_SOURCE_COMMIT = "24110a634c60ea5eda1ba18ce20ef3c7618c4c6c"
SIMONS_MODEL_ID = "abel-lab/Simons-{size}"
SIMONS_REVISIONS = {
    "25M":  "ea871af33d47bae63a695b2def374ed7a8839953",   # 25.1M
    "60M":  "7e637d0bd8e51fb4b7b8ef17f4b636d020a92cc7",   # 60.3M
    "178M": "b36d6364647d75a89a17703d9bfb2109b13c2427",   # 177.7M
    "297M": "4a5ab590fdcfbbcc630737188cdec1ba9e069a5a",   # 297.2M
}

_simons = {}
def simons_quantiles_from_contexts(contexts, h=1, size="25M"):
    """Simons' native nine-decile forecast at horizon ``h``, shape ``(n, 9)``
    at the levels in ``LEVELS9``.

    ``Simons.forecast`` on a ``[batch, time]`` history: univariate, no
    covariates, ``series_ids`` left at zero per row so each row is its own
    one-variate group (the cross-variate layer sees only that series). Every
    switch stated. The two checkpoint post-processing rules that would alter
    a signed change series are turned off in the loaded config:
    ``sign_clip=False`` (default True: clips to the sign of a one-signed
    history) and ``integer_snap=False`` (default True: rounds forecasts of
    non-negative integer histories). Native ensembling kept at its default,
    ``views=True``: the per-quantile median of four views (native, sign
    flipped, and the square-root views, which are used only when the whole
    context is nonnegative and otherwise fall back to native and flipped),
    then sorted. ``mixed`` is off on CPU. The multi-block rollout and its
    tail paths apply only beyond 512 steps (never reached here). Any
    crossing is impossible after the package's final sort (checked anyway).
    """
    import dataclasses
    import torch
    from simons import QUANTILES, Simons

    if h < 1:
        raise ValueError("h must be positive")
    if size not in SIMONS_REVISIONS:
        raise ValueError(f"unknown Simons size {size!r}")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if not np.allclose(QUANTILES, LEVELS9):
        raise ValueError(f"unexpected Simons quantile levels: {list(QUANTILES)}")
    if size not in _simons:
        model = Simons.from_pretrained(
            SIMONS_MODEL_ID.format(size=size), device=DEVICE,
            revision=SIMONS_REVISIONS[size])
        model.config = dataclasses.replace(model.config, sign_clip=False, integer_snap=False)
        _simons[size] = model.eval()
    model = _simons[size]
    batch = int(os.environ.get("SIMONS_BATCH", "64"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(values), batch):
            q = model.forecast(torch.from_numpy(values[i:i + batch]), horizon=h,
                               views=True)                   # (b, h, 9)
            q = q.float().cpu().numpy()
            if q.shape != (min(batch, len(values) - i), h, len(LEVELS9)):
                raise ValueError(f"unexpected Simons forecast shape {q.shape}")
            rows.append(q[:, h - 1, :].astype(float))
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected Simons quantile shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Simons produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("Simons produced crossing quantiles")
    return quantiles


def simons_dists(ch, h=1, size="25M", recon=None):
    """Simons native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles(f"simons-{size}", contexts, h,
                                    lambda: simons_quantiles_from_contexts(contexts, h=h, size=size))
        return _deciles_to_dists(quantiles, recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  simons failed: {e}", flush=True); return None


# ci-proto (Continuous Intelligence Limited, UK; code and weights released
# 2026-11-11: HF repo created 2026-11-11T10:21Z, fev-bench submission
# autogluon/fev#211 merged 2026-11-11; issue #329). 167,190,592 parameters
# (config.json), patch model with Mamba-3 and multivariate attention, components
# adapted from TiRex-2 and xLSTM (Apache-2.0, see the package NOTICE). Nine
# deciles 0.1..0.9. model.ckpt takes histories up to 16,384 steps; longer
# histories switch to model-long.ckpt (never reached at our CTX). Package
# continuousintelligence 0.1.1 from PyPI (github.com/continuousintelligence/ci),
# pinned in benchmarks/ciproto_requirements.lock; weights pinned to
# CIPROTO_MODEL_REVISION. Licence: "ci-proto Code and Model Licence" v1.0
# (Apache-2.0 plus Section 10: public attribution "Uses ci-proto, released by
# Continuous Intelligence. Continuous Intelligence does not endorse or approve
# this product or service." and a one-time e-mail notification to
# contact@continuousintelligence.co.uk when the work, or a product, service or
# AI model that uses its code, weights or OUTPUTS, is distributed or made
# available; purely internal use is exempt). Not gated. Training data is
# undisclosed ("a large corpus of real-world and synthetic time series"); the
# fev-bench submission declares trained_on_datasets = [] (no fev-bench data).
# Nothing is published about FRED, M4, Monash or GIFT-Eval.
CIPROTO_MODEL_ID = "ContinuousIntelligence/ci-proto"
CIPROTO_MODEL_REVISION = "ee3031351a151e3f6febf8c62b53e6ea1008bef6"

_ciproto = None
def ciproto_quantiles_from_contexts(contexts, h=1):
    """ci-proto's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    Each context row is forecast as its own univariate series: one target
    channel, no covariates, no timestamps, no ``series_ids``. The cohort path
    (``series_ids``) is deliberately NOT used: with the shipped tta.json it
    forecasts up to 100 rows jointly (``chunk_joint=100``) or adds the 8 most
    correlated other rows as joint targets (``joint_neighbours=8``). Our rows
    are rolling windows of one series sharing a synthetic time axis, so that
    path would mix series and leak later windows into earlier forecasts.

    Batching: ``CIPROTO_BATCH`` rows are stacked as independent *samples*
    (``[b, 1, ctx]``) into the package's internal ``_forecast._predict``,
    which is exactly what the public ``Forecaster.forecast(history[1, ctx])``
    calls with one sample; ``forecast_layout`` gives every sample its own group,
    so samples never attend to each other. ``CIPROTO_BATCH=1`` uses the public
    per-row ``forecast`` call instead.

    tta.json switches, every one stated. Turned OFF because they alter a
    signed change series: ``clip_nonnegative=False`` (default true: clamps at 0
    when the context is nonnegative), ``integer_round=False`` (default true:
    rounds when the context is all integers). Left at the shipped defaults
    (the model's own ensembling and calibration): ``postprocess=True`` with
    ``tta_sign_flip=True`` (averages the forecast of x and -x),
    ``tta_diff=True`` / ``tta_running_totals=True`` (forecasts differences of a
    context with a strong linear trend, R^2 >= 0.87, or a monotone running
    total, for h <= 48, then re-integrates), band calibration
    (``raw_band_scale=1.0``, ``raw_band_exponent=0.5``: identity at h=1;
    ``diff_band_scale=1.68``, ``diff_band_exponent=0.59`` on differenced rows),
    quantile sorting, ``bfloat16=True`` autocast. Inactive here:
    ``calendar_covariates`` (no timestamps), ``target_encode_categoricals``
    (no covariates), ``static_groups`` / ``joint_neighbours`` / ``chunk_joint``
    (no ``series_ids``).
    """
    import torch
    import continuousintelligence as ci
    from continuousintelligence.ci_proto._forecast import _predict

    global _ciproto
    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _ciproto is None:
        model = ci.load_model(CIPROTO_MODEL_ID, device="cuda" if DEVICE == "cuda" else "cpu",
                              revision=CIPROTO_MODEL_REVISION)
        model._tta = dict(model._tta, clip_nonnegative=False, integer_round=False)
        _ciproto = model
    model = _ciproto
    levels = model.quantiles.numpy().astype(float)
    if levels.shape != (9,) or not np.allclose(levels, LEVELS9):
        raise ValueError(f"unexpected ci-proto quantile levels: {levels.tolist()}")
    limit = model._model.config.context_len
    if limit is not None and values.shape[1] > limit:
        raise ValueError("context longer than the standard checkpoint's context_len")
    batch = int(os.environ.get("CIPROTO_BATCH", "64"))
    rows = []
    for i in range(0, len(values), batch):
        x = torch.from_numpy(values[i:i + batch])
        if batch == 1:
            q = model.forecast(x, horizon=h)[None]               # (1, 1, 9, h)
        else:
            q = _predict(model._model, x[:, None, :].to(model.device),
                         x.new_empty((len(x), 0, h)).to(model.device),
                         1, h, model._tta)                        # (b, 1, 9, h)
        q = q.float().numpy()
        if q.shape != (len(x), 1, 9, h):
            raise ValueError(f"unexpected ci-proto forecast shape {q.shape}")
        rows.append(q[:, 0, :, h - 1].astype(float))
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected ci-proto quantile shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("ci-proto produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("ci-proto produced crossing quantiles")   # postprocess sorts them
    return quantiles


def ciproto_dists(ch, h=1, recon=None):
    """ci-proto native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("ciproto", contexts, h,
                                    lambda: ciproto_quantiles_from_contexts(contexts, h=h))
        return _deciles_to_dists(quantiles, recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  ciproto failed: {e}", flush=True); return None


# iAmTime-base-forecast (Anish Saha and Konstantin Shmakov, Walmart; paper
# arXiv:2603.22586, March 2026; weights on the Hub 2026-09-25; fev-bench
# submission autogluon/fev#206 merged 2026-10-28; issue #329). 302,139,264
# parameters (F32): a T5-style encoder-decoder (12+12 layers, d_model 768)
# with a hierarchical multi-scope encoder over semantic tokens and a
# task-conditioned patch decoder with 4 routed experts. Patch 16, context
# 8192 (longer histories are truncated by the pipeline), 64 output patches
# (1024 steps) per forward pass. Native output: 21 quantile levels
# (0.01, 0.05, 0.10, ..., 0.95, 0.99) = LEVELS21. Instance-normalised input
# with an arcsinh squash (use_arcsinh=True) inverted by sinh on the way out:
# signed series are untouched, no clipping or rounding anywhere.
# Apache-2.0 code and weights, not gated. Package `iamtime` 0.1.0 installed
# from github.com/anishsaha12/iAmTime at IAMTIME_SOURCE_COMMIT (no PyPI
# release), pinned in benchmarks/iamtime_requirements.lock. Training corpus
# (paper Section 4 and Appendix N.1, Tables 23-24): ~30M series from the
# Chronos pretraining corpus (includes M4 Monthly and several Monash datasets:
# London Smart Meters, Pedestrian Counts, Rideshare, Electricity, Kaggle web
# traffic weekly), 2.5M series from a listed subset of GiftEvalPretrain,
# 200K UCR classification series, plus TSMixup / KernelSynth / synthetic
# multivariate augmentation. No FRED or FRED-MD in the training lists
# (FRED-MD/QD appear only as fev-bench evaluation tasks).
IAMTIME_MODEL_ID = "anishsaha/iAmTime-base-forecast"
IAMTIME_MODEL_REVISION = "05d3b6f2469945e4da13a5f6d831ce9f9102077e"
IAMTIME_SOURCE_COMMIT = "a4c90f1a7e2431c0f8b0767d7c6562adeb7a7ced"

_iamtime = None
def iamtime_quantiles_from_contexts(contexts, h=1):
    """iAmTime's native 21-level quantile forecast at horizon ``h``, one row
    per context: shape ``(n, 21)`` at the levels in ``LEVELS21``.

    Each context row is its own univariate query (the pipeline's "Format 3",
    a 2-D ``(batch, history)`` array): no covariates, no in-context
    demonstrations (``example_*`` inputs empty), no multivariate grouping, so
    rows never see each other. ``predict`` is called directly with
    ``prediction_length=h`` (always <= 1024, one forward pass, no
    autoregressive unroll) and ``limit_prediction_length=False`` (its
    default). ``predict_quantiles`` is bypassed because it can interpolate;
    we read the 21 trained levels unaltered.

    Post-processing switches: the package has none that clip to nonnegative
    or snap integers. Its own preprocessing is kept at the checkpoint
    defaults: instance normalisation (mean / standard deviation of the
    context) with ``use_arcsinh=True``, inverted exactly; contexts longer
    than ``context_length=8192`` would be left-truncated (ours are shorter).
    No ensembling (no sign-flip or patch averaging) exists in the package.
    The model does not enforce monotone quantiles, so crossings are
    rearranged by sorting (never raises pinball loss), as for Chronos-2 and
    Moirai 2.0. Float32 on CPU. Batch size via ``IAMTIME_BATCH``.
    """
    global _iamtime
    import torch
    from iAmTime.pipeline import iAmTimePipeline

    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _iamtime is None:
        _iamtime = iAmTimePipeline.from_pretrained(
            IAMTIME_MODEL_ID, revision=IAMTIME_MODEL_REVISION,
            device_map="cuda" if DEVICE == "cuda" else "cpu", torch_dtype=torch.float32)
        _iamtime.model.eval()
    pipe = _iamtime
    levels = np.asarray(pipe.quantiles, dtype=float)
    if levels.shape != (21,) or not np.allclose(levels, LEVELS21):
        raise ValueError(f"unexpected iAmTime quantile levels: {levels.tolist()}")
    if values.shape[1] > pipe.model.iamtime_config.context_length:
        raise ValueError("context longer than the checkpoint's context_length")
    batch = int(os.environ.get("IAMTIME_BATCH", "64"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(values), batch):
            q = pipe.predict(values[i:i + batch], prediction_length=h,
                             limit_prediction_length=False)          # (b, 21, h)
            q = np.asarray(q.float().cpu().numpy(), dtype=float)
            if q.shape != (len(values[i:i + batch]), 21, h):
                raise ValueError(f"unexpected iAmTime forecast shape {q.shape}")
            rows.append(q[:, :, h - 1])
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS21)):
        raise ValueError(f"unexpected iAmTime quantile shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("iAmTime produced nonfinite quantiles")
    # iAmTime does not enforce monotone levels; crossings are rearranged by
    # sorting (never raises pinball loss)
    return np.sort(quantiles, axis=1)


def iamtime_dists(ch, h=1):
    """iAmTime native 21 quantile levels reconstructed as benchmark ``Dist``
    objects through the TiRex-2 fixed-bandwidth reconstruction, as for
    t0-gamma(q21) (spacing from ``FM_Q_SPACING``)."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("iamtime", contexts, h,
                                    lambda: iamtime_quantiles_from_contexts(contexts, h=h))
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(LEVELS21, row, spacing_multiplier=spacing)
                for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  iamtime failed: {e}", flush=True); return None


# TimeSSM-2.5M (Yvann Vincent, independent; weights on the Hub 2026-10-11;
# issue #329). 2,525,772 parameters: six gated S4D blocks (complex diagonal
# state, d_model 192, d_state 32), one token per step, a learned future token,
# a nine-quantile head (0.1..0.9) built monotone by construction (median plus
# cumulative softplus widths). Apache-2.0 code and weights, not gated. Package
# installed from github.com/IUseAMouse/TimeSSM at TIMESSM_SOURCE_COMMIT (no
# PyPI release), pinned in benchmarks/timessm_requirements.lock. Trained from
# scratch on 106 corpus files (corpus_v3_frequencies.yaml in the HF repo):
# LOTSA subsets at revision 8191fd29, three Chronos datasets (ercot,
# mexico_city_bikes, ushcn_daily, plus their 2x/3x decimations; dominick is on
# the allowlist of TimeJEPA's prepare_chronos.py but absent from the 106-file
# table) and synthetic families. Every LOTSA subset matching m4/m3/m1, any
# GIFT-Eval source, nn5 aside, or the Nixtla long-horizon sets is excluded by
# TimeJEPA's lotsa.py; no fred_md, no M4 (hourly or otherwise), no tourism/M1/M3
# in the table. Monash-origin sets that ARE in it: australian_electricity_demand,
# bitcoin_with_missing, london_smart_meters_with_missing, nn5_daily_with_missing,
# pedestrian_counts, solar_power, sunspot_with_missing, wind_farms_with_missing,
# wind_power. Known defect (model card): q90 equals q80 on practically every
# input, so the upper fan has eight distinct quantiles.
TIMESSM_MODEL_ID = "IUseAMouse/timessm-2.5m"
TIMESSM_MODEL_REVISION = "b0c5f6894652823201e56b82020dda55e39c57fb"
TIMESSM_SOURCE_COMMIT = "969e006d711763a1ff92488b80f02d436a2fe320"

# Season of the reference cycle in steps, per corpus arm (ARM_CORPUS prefix),
# by the package's own FlowState rule (timessm.frequency.season_length): weekly
# 365/7, monthly 12, daily 365 (FRED daily is Econ/Fin: no weekly rhythm),
# hourly 24. The rate scale is w = 24 / season clamped to the trained range.
TIMESSM_SEASONS = {"weekly": 365.0 / 7.0, "monthly": 12.0, "daily": 365.0,
                   "m4-hourly": 24.0, "hourly": 24.0}

_timessm = None
def _timessm_season():
    s = os.environ.get("TIMESSM_SEASON")
    if s:
        return float(s)
    arm = os.environ.get("ARM_CORPUS", "")
    for prefix in sorted(TIMESSM_SEASONS, key=len, reverse=True):
        if arm == prefix or arm.startswith(prefix + "-"):
            return TIMESSM_SEASONS[prefix]
    raise ValueError(f"TimeSSM needs a declared frequency: unknown ARM_CORPUS {arm!r} "
                     "(set TIMESSM_SEASON)")


def timessm_quantiles_from_contexts(contexts, h=1):
    """TimeSSM-2.5M's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    The bare model, as the package's public ``model.forecast(context, h, w=w)``
    ships it: one forward pass per context row, each row its own univariate
    series (no covariates, no cross-series state). The rate scale ``w`` comes
    from the corpus frequency (``_timessm_season``), as the card requires
    ("evaluated without the frequency it is not the model of this card").

    Switches, every one stated. The package has no nonnegativity clip and no
    integer snapping. Its robust arcsinh scaler clamps the inverse to the
    context envelope [min - 10*w, max + 10*w], w = max(range, scale); this is
    monotone, inactive on any plausible forecast and not exposed as a switch,
    so it is left on. Not applied (they live in the TimeJEPA GIFT harness, not
    in the package): RateIN backtest resampling (20 to 40 forecasts per
    series), sign-flip averaging, and the nine per-level calibration factors
    (calibration_gamma.json). The card reports both; this is its "bare model"
    configuration. Dropout is off (eval mode).
    """
    import torch
    from timessm import from_pretrained, delta_scale

    global _timessm
    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _timessm is None:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        _timessm = from_pretrained(TIMESSM_MODEL_ID, device=DEVICE,
                                   revision=TIMESSM_MODEL_REVISION)
    model = _timessm
    w = delta_scale(_timessm_season(), *model.delta_range)
    batch = int(os.environ.get("TIMESSM_BATCH", "64"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(values), batch):
            x = torch.from_numpy(values[i:i + batch]).to(DEVICE)
            out = model.forecast(x, h, w=w)
            levels = np.asarray(out["quantile_levels"].cpu() if hasattr(out["quantile_levels"], "cpu")
                                else out["quantile_levels"], dtype=float).reshape(-1)
            if levels.shape != (9,) or not np.allclose(levels, LEVELS9):
                raise ValueError(f"unexpected TimeSSM quantile levels: {levels.tolist()}")
            q = out["quantiles_denorm"].float().cpu().numpy()          # (b, h, 9)
            if q.shape != (len(x), h, len(LEVELS9)):
                raise ValueError(f"unexpected TimeSSM forecast shape {q.shape}")
            rows.append(q[:, h - 1, :].astype(float))
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected TimeSSM quantile shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("TimeSSM produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("TimeSSM produced crossing quantiles")   # monotone by construction
    return quantiles


def timessm_dists(ch, h=1, recon=None):
    """TimeSSM-2.5M native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("timessm", contexts, h,
                                    lambda: timessm_quantiles_from_contexts(contexts, h=h))
        return _deciles_to_dists(quantiles, recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  timessm failed: {e}", flush=True); return None


# Hirondel-7M (Tncrd, a single anonymous author "The Hirondel Author"; Hugging
# Face repo created 2026-10-23, code v1.0.0 the same week, v1.1.0 2026-11-02;
# issue #329). 7.5M parameters: patch-16 looped stack of delta-rule and
# attention blocks, asinh input transform, plus a coarse 4x block-mean reading
# of history beyond the 2,048-step fine window (inactive at our CTX). Apache-2.0
# code and weights, not gated (NOTICE must be kept when redistributing).
# Package hirondel 1.1.0 from github.com/tncrd/hirondel at
# HIRONDEL_SOURCE_COMMIT (tag v1.1.0; PyPI release not out), pinned in
# benchmarks/hirondel_requirements.lock (.venv-hirondel); weights pinned to
# HIRONDEL_MODEL_REVISION. Native output: the nine deciles 0.1..0.9, monotone
# by construction (softplus increments outward from the median). The
# package's 0.01/0.05/0.95/0.99 levels are exponential-tail extrapolations
# (GluonTS ExponentialTailApproximation), not model outputs, and are not used.
# Training data (DATA.md): 56 real sources plus ~50% synthetic windows. No
# FRED, fred_md, M4 or GIFT-Eval test data; no Monash archive copies (sources
# taken from their origins), but ERA5 was accessed via GiftEvalPretrain. M1,
# M3, Eurostat short-term business statistics (sts_inpr_m, sts_trtu_m,
# sts_copr_m) and Statistics Canada tables 16-10-0047-01, 20-10-0008-01,
# 25-10-0015-01 are in: the same national industrial-production, retail and
# manufacturing quantities appear in our monthly FRED corpus as OECD MEI
# re-publications (e.g. DEUPROINDMISMEI, CANPROINDMISMEI).
HIRONDEL_MODEL_ID = "Tncrd/Hirondel-7M"
HIRONDEL_MODEL_REVISION = "52f2a78363dc92a37257daf4a469066dc7103c5e"
HIRONDEL_SOURCE_COMMIT = "89a23388694637bea7365d06fa2ac982ff1546e1"   # tag v1.1.0

_hirondel = None
def hirondel_quantiles_from_contexts(contexts, h=1):
    """Hirondel's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``
    at the levels in ``LEVELS9``.

    ``HirondelForecaster.forecast`` on a ``[n, ctx]`` array: each row its own
    univariate series, no covariates (``future_covariates=None``, so the
    ridge/gate path never runs), no cross-series information (the model has
    none). Every switch stated. Turned OFF because it alters a signed change
    series: ``clip_nonnegative=False`` (config default true: clamps every
    quantile at 0 when the whole context is >= 0). Left at the shipped
    default, the model's own ensembling: ``flip=True`` (the average of the
    forecast of x and the mirrored forecast of -x, two passes). Internal
    bounds kept, both inert on change series: ``output_clip=15`` in asinh
    units (|z| <= sinh(15) ~ 1.6e6 context standard deviations) and
    ``range_margin=1e4`` (outputs bounded to the context range widened by
    1e4 standard deviations). The coarse reading is used only for histories
    longer than 2,048 steps (never at our CTX). The model always decodes its
    native 720-step horizon and the package cuts it to ``h``. There is no
    integer snapping. ``HIRONDEL_BATCH`` rows per forward pass.
    """
    import torch
    from hirondel import HirondelForecaster

    global _hirondel
    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    batch = int(os.environ.get("HIRONDEL_BATCH", "256"))
    if _hirondel is None:
        _hirondel = HirondelForecaster.from_pretrained(
            HIRONDEL_MODEL_ID, device="cuda" if DEVICE == "cuda" else "cpu",
            revision=HIRONDEL_MODEL_REVISION)
    model = _hirondel
    model.batch_size = batch
    levels = np.asarray(model.cfg.quantile_levels, dtype=float)
    if levels.shape != (9,) or not np.allclose(levels, LEVELS9):
        raise ValueError(f"unexpected Hirondel quantile levels: {levels.tolist()}")
    if values.shape[1] > model.cfg.context_length:
        raise ValueError("context longer than Hirondel's fine window (coarse path not intended)")
    with torch.no_grad():
        fc = model.forecast(values, prediction_length=h, flip=True,
                            clip_nonnegative=False, future_covariates=None)
    q = np.asarray(fc.quantiles, dtype=float)              # (n, h, 9)
    if q.shape != (len(values), h, len(LEVELS9)):
        raise ValueError(f"unexpected Hirondel forecast shape {q.shape}")
    quantiles = q[:, h - 1, :]
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Hirondel produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("Hirondel produced crossing quantiles")   # monotone head; checked anyway
    return quantiles


def hirondel_dists(ch, h=1, recon=None):
    """Hirondel native deciles reconstructed as benchmark ``Dist`` objects."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("hirondel", contexts, h,
                                    lambda: hirondel_quantiles_from_contexts(contexts, h=h))
        return _deciles_to_dists(quantiles, recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  hirondel failed: {e}", flush=True); return None


# ---- CSP: Conformal Seasonal Pools (Manokhin, arXiv:2605.03789; issue #329) ----
# Training-free sampler (not a foundation model; same integration pattern). The
# author's reference package valeman/csp-forecaster, MIT licence, numpy only,
# not on PyPI: pip install git+https://github.com/valeman/csp-forecaster.git@
# 529d91865b2c8c6c0c08192c1a2ea35cfb94877c (v0.2.0 code, 2026-07-28; the two
# later commits are README only). benchmarks/csp_requirements.lock.
# The earlier comparison (comparisons/laplace-vs-csp, opponents.py) ran v0.1.4.
# v0.2.0 changes only _residuals_lag: when the calibration window yields fewer
# than MIN_RESIDUALS=8 lag-L residuals it widens to the full history, then to a
# shorter lag rescaled by sqrt(L/l). At h=1 that never fires here: run_arm
# guarantees >= CTX+12 = 140 points of history, so the half-history calibration
# window minus lag m <= 52 leaves >= 18 residuals. At h > m (lag 2m) it can.
#
# Protocol. At each of the fs.TEST test steps the pool is fit on the trailing
# CSP_FIT_WIN observations ending at the forecast origin (h-1 steps before the
# target, the same origin convention as laplace_dists and the FM arms) and
# draws CSP_NSAMPLES samples; samples[h-1] becomes a Dist by fs.sample_dist,
# the Silverman KDE every canonical sampling arm uses (Sundial, NPTS, PyMC).
# The old comparison used bench_core.grid_dist on a 41-point quantile grid
# (taus 0.02..0.98); those numbers are therefore not byte-comparable with the
# July table, by design: the canonical store converts samples one way.
#
# Context. fs.CTX=128 is too short for CSP: at m=52 it is 2.5 cycles, so the
# adaptive rule caps the seasonal pool weight at 0.3, each phase pool holds 2-3
# values, and the lag-52 calibration set has 12 residuals. CSP is a fitted-on-
# history method like the classical arms, so it gets their fit window
# (CLASSICAL_FIT_WIN, default 750, the same 750 the July study used): 14 weekly
# cycles, 62 monthly, 31 hourly. run_arm caps ch at fs.HIST=1000, so the window
# is min(750, available history).
#
# Season period from ARM_CORPUS (corpus.ARMS): daily m=5 (business-day week,
# prices included), weekly 52, monthly 12, m4-hourly 24. Derived corpora match
# on prefix (weekly-gp -> 52, monthly-fx3 -> 12, hourly-gp -> 24, daily-gp ->
# 5, null-*/perm-daily -> 5). CSP_M overrides. Unknown corpus: m=1 (no
# seasonal pool; CSP reduces to random-walk point + conformal residuals), with
# a one-time warning.
CSP_FIT_WIN = int(os.environ.get("CSP_FIT_WIN", os.environ.get("CLASSICAL_FIT_WIN", 750)))
CSP_NSAMPLES = int(os.environ.get("CSP_NSAMPLES", 256))
CSP_REVISION = "529d91865b2c8c6c0c08192c1a2ea35cfb94877c"
# variant -> ConformalSeasonalPool kwargs. "default" = the package's recommended
# defaults (README): adaptive=True, residual_mode="h_step", decay_unit="step",
# exp_lambda=0.01, pool_weight=0.5, cal_fraction=0.5, mode="fast",
# orientation=False (orientation moves reported interval bounds only, never the
# samples). "paper" = the paper-exact pool construction. At h <= m the residual
# lag is m under either residual_mode, so at h=1 "paper" isolates decay_unit.
CSP_VARIANTS = {
    "default": dict(adaptive=True, residual_mode="h_step", decay_unit="step",
                    exp_lambda=0.01, pool_weight=0.5, cal_fraction=0.5,
                    mode="fast", orientation=False),
    "paper":   dict(adaptive=True, residual_mode="paper", decay_unit="cycle",
                    exp_lambda=0.01, pool_weight=0.5, cal_fraction=0.5,
                    mode="fast", orientation=False),
}
_CSP_SEASON = (("m4-hourly", 24), ("hourly", 24), ("weekly", 52),
               ("monthly", 12), ("daily", 5), ("null-", 5), ("perm-daily", 5))
_csp_warned = False


def csp_season():
    """Season period m for the current ARM_CORPUS (CSP_M overrides)."""
    global _csp_warned
    if os.environ.get("CSP_M"):
        return max(1, int(os.environ["CSP_M"]))
    c = os.environ.get("ARM_CORPUS", "")
    for prefix, m in _CSP_SEASON:
        if c.startswith(prefix):
            return m
    if not _csp_warned:
        print(f"  csp: no season period for ARM_CORPUS={c!r}; using m=1 (non-seasonal)",
              flush=True)
        _csp_warned = True
    return 1


def csp_dists(ch, h=1, variant="default"):
    """TEST per-step CSP predictives at horizon h, refit at every step on the
    trailing CSP_FIT_WIN observations ending at the forecast origin.

    Seeded: one base seed per series from the SHA-1 of its values, combined with
    the step index, so reruns and shards reproduce exactly and both variants
    share common random numbers.
    """
    try:
        from csp_forecaster import ConformalSeasonalPool
        kw = CSP_VARIANTS[variant]
        y = np.asarray(ch, float)
        n = len(y)
        if not np.all(np.isfinite(y)):
            raise ValueError("non-finite values in the series")
        start = n - fs.TEST
        m = csp_season()
        base = int(hashlib.sha1(y.tobytes()).hexdigest()[:8], 16)
        out = []
        for t in range(start, n):
            org = t - (h - 1)                    # history ends at the forecast origin
            hist = y[max(0, org - CSP_FIT_WIN):org]
            if len(hist) <= max(2 * m, 10):
                raise ValueError(f"history {len(hist)} too short for m={m}")
            rs = np.random.default_rng([base, t])
            f = ConformalSeasonalPool(random_state=rs, **kw).fit(hist, seasonal_period=m)
            s = np.asarray(f.predict(H=h, n_samples=CSP_NSAMPLES).samples[h - 1], float)
            if s.shape != (CSP_NSAMPLES,) or not np.all(np.isfinite(s)):
                raise ValueError("bad sample block")
            out.append(fs.sample_dist(s))
        return out
    except Exception as e:                       # noqa: BLE001
        print(f"  csp failed: {e}", flush=True)
        return None


# ---- registry lines (inside make_registry) ----
#       "TimeSSM-2.5M":       lambda ch: timessm_dists(ch, h),   # #329
#       "TimeSSM-2.5M(wide)": lambda ch: timessm_dists(ch, h, recon=_wide_recon()),


_timeh2o = {}
_timeh2o_memo = {}
def timeh2o_quantiles_from_contexts(contexts, h=1, size="v1", all_steps=False):
    """TimeH2O's native nine-decile forecast at horizon ``h``, shape ``(n, 9)``.

    Package defaults kept for the model's own ensembling (``patch_ensemble``
    over trained patch sizes, ``flip_equivariant`` blend); the two
    post-processing switches that would truncate or round a signed change
    series are off (``clip_nonnegative=False``, ``snap_integer=False``).
    One forward pass per (series, horizon, window) is memoised so the tight
    and generous reconstructions share it.
    """
    from h2ofm import TimeH2O
    if h < 1:
        raise ValueError("h must be positive")
    if size not in TIMEH2O_REVISIONS:
        raise ValueError(f"unknown TimeH2O size {size!r}")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    key = (size, h, fs.TEST, bool(all_steps), hashlib.sha1(values.tobytes()).hexdigest())
    if key in _timeh2o_memo:
        return _timeh2o_memo[key]
    if size not in _timeh2o:
        _timeh2o[size] = TimeH2O.from_pretrained(
            f"h2oai/timeh2o-{size}", device=DEVICE, revision=TIMEH2O_REVISIONS[size])
    model = _timeh2o[size]
    batch = int(os.environ.get("TIMEH2O_BATCH", "64"))
    rows = []
    for i in range(0, len(values), batch):
        fcs = model.forecast_many(values[i:i + batch], horizon=h, quantile_levels=tuple(LEVELS9),
                                  clip_nonnegative=False, snap_integer=False)
        for fc in fcs:
            q = np.asarray(fc.quantiles, dtype=float)              # (h, 9)
            if q.shape != (h, len(LEVELS9)):
                raise ValueError(f"unexpected TimeH2O forecast shape {q.shape}")
            rows.append(q if all_steps else q[h - 1])
    if all_steps:
        full = _check_all_steps("TimeH2O", np.stack(rows), len(values), h, LEVELS9)
        _timeh2o_memo.clear(); _timeh2o_memo[key] = full
        return full
    quantiles = np.stack(rows)
    if quantiles.shape != (len(values), len(LEVELS9)):
        raise ValueError(f"unexpected TimeH2O quantile shape {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("TimeH2O produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("TimeH2O produced crossing quantiles")
    _timeh2o_memo.clear(); _timeh2o_memo[key] = quantiles
    return quantiles


def timeh2o_dists(ch, h=1, size="v1", recon=None, levels=False):
    """TimeH2O deciles reconstructed as benchmark ``Dist`` objects: the tight
    ``quantile_dist`` by default (comparable with the other nine-decile
    models' tight arms), or ``recon`` such as ``nozzles.nozzle_wide``.
    ``levels=True`` feeds the running level (see ``_level_ctx_batch``)."""
    try:
        if levels:
            if h != 1:
                return None
            contexts, last, is_log = _level_ctx_batch(ch)
            quantiles = _level_q_to_change(
                timeh2o_quantiles_from_contexts(contexts, h=1, size=size), last, is_log)
        else:
            source = ch if h == 1 else ch[:len(ch) - (h - 1)]
            contexts = fs._ctx_batch(source)
            quantiles = timeh2o_quantiles_from_contexts(contexts, h=h, size=size)
        rec = recon or fs.quantile_dist
        return [rec(LEVELS9, row) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  timeh2o failed: {e}", flush=True); return None


# Tafsut (Huawei GTS + EURECOM, 2026-08): univariate base, 105M, MIT. GIFT-Eval
# CRPS 0.481 (non-leaking). Trained on synthetic series then GiftEvalPretrain and
# Chronos data, eval-benchmark overlap excluded per the card; FRED/M4 not stated.
TAFSUT_REVISIONS = {"base": "a17c92cbab2cccecbf033406644af88586f6731c"}
_tafsut, _tafsut_memo = {}, {}


def tafsut_quantiles_from_contexts(contexts, h=1, size="base"):
    """Tafsut's native quantiles at horizon ``h``: ``(levels, array (n, q))``.

    ``tafsut.forecast`` returns ``(batch, horizon, q)`` at the checkpoint's own
    ``cfg.quantiles``. One forward pass per (series, horizon, window) is memoised
    so the tight and generous reconstructions share it.
    """
    from tafsut import TafsutModel, forecast
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (size, h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _tafsut_memo:
        return _tafsut_memo[key]
    if size not in _tafsut:
        _tafsut[size] = TafsutModel.from_pretrained(
            f"Tafsut-FM/tafsut-univariate-{size}", device=DEVICE, revision=TAFSUT_REVISIONS[size])
    model = _tafsut[size]
    levels = [float(q) for q in model.cfg.quantiles]
    out = forecast(model, values, horizon=h)
    q = np.asarray(out.detach().cpu().numpy(), dtype=float)
    if q.shape != (len(values), h, len(levels)):
        raise ValueError(f"unexpected Tafsut forecast shape {q.shape}")
    q = q[:, h - 1, :]
    if not np.all(np.isfinite(q)):
        raise ValueError("Tafsut produced nonfinite quantiles")
    if np.any(np.diff(q, axis=1) < 0.0):
        raise ValueError("Tafsut produced crossing quantiles")
    _tafsut_memo.clear(); _tafsut_memo[key] = (levels, q)
    return levels, q


def tafsut_dists(ch, h=1, size="base", recon=None):
    """Tafsut quantiles as benchmark ``Dist`` objects: tight ``quantile_dist`` by
    default, or ``recon`` (``_wide_recon()``) for the generous reconstruction."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = tafsut_quantiles_from_contexts(fs._ctx_batch(source), h=h, size=size)
        rec = recon or fs.quantile_dist
        return [rec(levels, row) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  tafsut failed: {e}", flush=True); return None


# ChakraTS-OS-10M (YHat Labs; weights on the Hub 2026-11-20, downloadable
# without a Hugging Face login since 2026-11-26; fev-bench submission
# autogluon/fev#219 merged 2026-11-23; foundationalprediction#16). 10.6M
# parameters: a decoder-only transformer over patches of 16 steps (model card).
# Native output: 21 quantile levels (0.01, 0.05, 0.10, ..., 0.95, 0.99) =
# LEVELS21. Package yhatmodels 0.1.1 from PyPI (Apache-2.0,
# github.com/yhatlabs/yhatmodels), pinned in benchmarks/chakrats_requirements.lock;
# weights pinned to CHAKRATS_MODEL_REVISION. Licence: Chakra Non-Commercial
# Model License 1.0 (research, evaluation and benchmarking; benchmark results
# may be published without prior approval, Section 6; a benchmark or
# leaderboard entry names the model "ChakraTS-OS" and cites its model card,
# Section 5.2). The licence is accepted once with a yhatlabs.com account at
# https://yhatlabs.com/models/license?license=chakra-nc-1.0&model=ChakraTS-OS-10M
# before the first download; the token that page shows goes in
# YHAT_MODELS_TOKEN. Training data per the model card: synthetic series and
# public real-world time-series data.
CHAKRATS_MODEL_ID = "yhatlabs/ChakraTS-OS-10M"
CHAKRATS_MODEL_REVISION = "a3e12f05a8fbe937421dcd3979d1a0fc07d198b2"

_chakrats = None
def chakrats_quantiles_from_contexts(contexts, h=1):
    """ChakraTS-OS-10M's native 21-level quantile forecast at horizon ``h``,
    one row per context: shape ``(n, 21)`` at the levels in ``LEVELS21``.

    Each context row is forecast as its own univariate series: no covariates
    and no cross-series grouping (``cross_series`` stays off), so rows never
    read each other. Kept at the model's defaults: the "pro" preset (the
    history is read at every patch size the model was trained on and the
    forecasts averaged, for horizons up to 400) and sign-flip averaging
    (``flip="all"``: the forecast of -x, negated, is averaged in). Switched off
    because they alter a signed change series: the nonnegativity clip
    (``clip``) and integer snapping (``snap``).
    """
    from yhatmodels import ChakraTS

    global _chakrats
    if h < 1:
        raise ValueError("h must be positive")
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _chakrats is None:
        model = ChakraTS.from_pretrained(CHAKRATS_MODEL_ID, device=DEVICE,
                                         revision=CHAKRATS_MODEL_REVISION)
        model.presets = {name: dict(settings, clip=False, snap=False)
                         for name, settings in model.presets.items()}
        _chakrats = model
    model = _chakrats
    levels = np.asarray(model.info["native_quantile_levels"], dtype=float)
    if levels.shape != (21,) or not np.allclose(levels, LEVELS21):
        raise ValueError(f"unexpected ChakraTS quantile levels: {levels.tolist()}")
    batch = int(os.environ.get("CHAKRATS_BATCH", "256"))
    rows = []
    for i in range(0, len(values), batch):
        q = np.asarray(model.forecast(values[i:i + batch], h, quantiles="all"), dtype=float)
        if q.shape != (len(values[i:i + batch]), h, 21):
            raise ValueError(f"unexpected ChakraTS forecast shape {q.shape}")
        rows.append(q[:, h - 1, :])
    quantiles = np.concatenate(rows, axis=0)
    if quantiles.shape != (len(values), len(LEVELS21)):
        raise ValueError(f"unexpected ChakraTS quantile shape: {quantiles.shape}")
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("ChakraTS produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("ChakraTS produced crossing quantiles")
    return quantiles


def chakrats_dists(ch, h=1, levels="q9"):
    """ChakraTS-OS-10M native quantiles reconstructed as benchmark ``Dist``
    objects, as for Timestral: ``levels="q9"`` keeps the nine deciles and the
    TiRex-2 reconstruction; ``"q21"`` feeds all 21 levels to the same
    fixed-bandwidth reconstruction. Both arms share one forecast."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("chakrats", contexts, h,
                                    lambda: chakrats_quantiles_from_contexts(contexts, h=h))
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        if levels == "q9":
            return [fixed_bandwidth_quantile_dist(
                LEVELS9, row[_Q9_IN_21], spacing_multiplier=spacing
            ) for row in quantiles]
        return [fixed_bandwidth_quantile_dist(
            LEVELS21, row, spacing_multiplier=spacing
        ) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  chakrats failed: {e}", flush=True); return None


# EXAONE Forecast for Finance 1.0 (LG AI Research, 2026-09; arXiv 2609.04239).
# 202M parameters, an attention-free convolutional network pretrained on a
# synthetic financial corpus (heavy tails, volatility clustering, jumps, regime
# shifts); context 512, inputs on their natural scale (it normalizes inside).
# Native output: 21 quantile levels. Package exaone-forecast 1.0.0 from
# github.com/LGAI-Research/EXAONE-Forecast at commit 1ef132e (pinned in
# benchmarks/exaone_requirements.lock); weights pinned to EXAONE_REVISION. The
# package's default repo id (LG-AI-Research/EXAONE-Finance-1.0) now redirects,
# so the current name is passed. Licence: EXAONE AI Model License (research and
# evaluation; results may be published, Section 2.1b; a publication names the
# model and its version, Section 4.3; no commercial use).
EXAONE_REPO = "LG-AI-Research/EXAONE-Forecast-for-Finance-1.0"
EXAONE_REVISION = "2ff63dc948c52046767dc67658ceef1dabbfb5a2"
_exaone = None


def exaone_quantiles_from_contexts(contexts, h=1):
    """EXAONE Finance's native 21-level quantile forecast at horizon ``h``, one
    row per context: shape ``(n, 21)`` at the levels in ``LEVELS21``. Each row is
    forecast as its own series; contexts shorter than 512 are left-padded with
    NaN by the package, as it does for any short series."""
    from exaone_forecast.finance import from_pretrained

    global _exaone
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _exaone is None:
        _exaone = from_pretrained(device=DEVICE, repo_id=EXAONE_REPO, revision=EXAONE_REVISION)
    model = _exaone
    levels = np.asarray(model.quantiles, dtype=float)
    if levels.shape != (21,) or not np.allclose(levels, LEVELS21):
        raise ValueError(f"unexpected EXAONE quantile levels: {levels.tolist()}")
    q = np.asarray(model.predict(list(values), h), dtype=float)
    if q.shape != (len(values), 21, h):
        raise ValueError(f"unexpected EXAONE forecast shape {q.shape}")
    quantiles = q[:, :, h - 1]
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("EXAONE produced nonfinite quantiles")
    # EXAONE does not enforce monotone levels: rejecting crossings dropped 111 of
    # 3,013 weekly series (2026-12-04), the ones it handles worst. Crossings are
    # rearranged by sorting, as for Chronos-2, which never raises pinball loss
    # (Chernozhukov, Fernandez-Val and Galichon 2010).
    return np.sort(quantiles, axis=1)


def exaone_dists(ch, h=1, levels="q9"):
    """EXAONE Finance quantiles as benchmark ``Dist`` objects, as for ChakraTS:
    ``"q9"`` keeps the nine deciles, ``"q21"`` all 21 levels, both through the
    same fixed-bandwidth reconstruction. Both arms share one forecast."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("exaone", contexts, h,
                                    lambda: exaone_quantiles_from_contexts(contexts, h=h))
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        if levels == "q9":
            return [fixed_bandwidth_quantile_dist(
                LEVELS9, row[_Q9_IN_21], spacing_multiplier=spacing
            ) for row in quantiles]
        return [fixed_bandwidth_quantile_dist(
            LEVELS21, row, spacing_multiplier=spacing
        ) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  exaone failed: {e}", flush=True); return None


# Cisco Time Series Model 1.5 (Cisco / Splunk, 2026-11-24), 254M, a multi-
# resolution decoder in the TimesFM line; Apache-2.0, not gated. Package
# cisco-tsm 1.0.4 from PyPI (benchmarks/cisco_requirements.lock); weights
# pinned to CISCO_REVISION and loaded from that snapshot (load_model itself
# takes no revision). Native output: 15 quantile levels (CISCO_LEVELS). Kept at
# the vendor's defaults: flip-equivariance averaging on, no calendar features
# (the store carries no timestamps). Switched off because they alter a signed
# change series: the package clips a forecast at zero when every observed value
# is nonnegative and rounds it when every observed value is an integer. It
# decides both per series in postprocessing.gates, with no option to turn them
# off, so the adapter replaces gates with one that answers (False, False).
CISCO_REPO = "cisco-ai/cisco-time-series-model-1.5"
CISCO_REVISION = "89bba9c646e2408c6872b4ccb84ae8729a89d051"
CISCO_LEVELS = [0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 0.99]
_cisco = None


def cisco_quantiles_from_contexts(contexts, h=1):
    """CTSM 1.5's native 15-level quantile forecast at horizon ``h``, one row per
    context: shape ``(n, 15)`` at CISCO_LEVELS. Each row is its own series."""
    global _cisco
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if _cisco is None:
        from huggingface_hub import hf_hub_download
        from ctsm_1p5.modeling import load_model, postprocessing, constants
        if [float(q) for q in constants.QUANTILES] != CISCO_LEVELS:
            raise ValueError(f"unexpected CTSM quantile levels: {constants.QUANTILES}")
        postprocessing.gates = lambda x: (False, False)      # no clip at zero, no integer snap
        path = hf_hub_download(CISCO_REPO, "model.safetensors", revision=CISCO_REVISION)
        _cisco = load_model(checkpoint_path=path, device=DEVICE, use_timestamps=False)
    out = _cisco.forecast(list(values), horizon_len=h, batch_size=int(os.environ.get("CISCO_BATCH", "64")))
    if len(out) != len(values):
        raise ValueError(f"unexpected CTSM batch size {len(out)}")
    quantiles = np.array([[float(np.asarray(r["quantiles"][str(q)])[h - 1]) for q in CISCO_LEVELS]
                          for r in out])
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("CTSM produced nonfinite quantiles")
    if np.any(np.diff(quantiles, axis=1) < 0.0):
        raise ValueError("CTSM produced crossing quantiles")
    return quantiles


def cisco_dists(ch, h=1):
    """CTSM 1.5's 15 native levels through the fixed-bandwidth reconstruction."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = _memo_quantiles("cisco", contexts, h,
                                    lambda: cisco_quantiles_from_contexts(contexts, h=h))
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(CISCO_LEVELS, row, spacing_multiplier=spacing)
                for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  cisco failed: {e}", flush=True); return None


# Bantham (digiLab, 2026-12-04), 1.2M and 4.7M parameters, Apache-2.0, served as ONNX
# graphs (package bantham 0.1.0: numpy and onnxruntime only; bantham_requirements.lock).
# Trained on engineering and physical series, physics simulations and synthetic
# priors, "not on the public benchmark collections" (README). It emits a quantile lane
# at 11 levels and a lane of joint sample paths; the arm scores the quantile lane and
# skips the paths (num_paths=0). The default graph carries the pre-trained guide
# ("Bayesian Guiding"). Floors and ceilings are left unset: the series are signed
# changes. Weights pinned to BANTHAM_REVISIONS.
BANTHAM_LEVELS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
BANTHAM_REVISIONS = {"1.2M": "b78b63763d895a18d15eade907766283a4a71e32",
                     "4.7M": "19c45c4eabe4791f11d5d9f6bac91e956909b46a"}
_bantham = {}


def bantham_quantiles_from_contexts(contexts, h=1, size="1.2M", guided=True):
    """Bantham's 11 native quantiles at horizon ``h``, shape (n, 11) at BANTHAM_LEVELS."""
    from bantham import Forecaster
    values = np.ascontiguousarray(contexts, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if (size, guided) not in _bantham:
        _bantham[(size, guided)] = Forecaster.from_pretrained(f"digiLab-ai/bantham-{size}", guided=guided,
                                                    revision=BANTHAM_REVISIONS[size])
    fc = _bantham[(size, guided)].forecast(values, prediction_length=h, num_paths=0)
    levels = [round(float(q), 4) for q in getattr(fc, "quantile_levels", BANTHAM_LEVELS)]
    if levels != BANTHAM_LEVELS:
        raise ValueError(f"unexpected Bantham quantile levels: {levels}")
    q = np.asarray(fc.quantiles, dtype=float)              # (B, V, H, 11)
    if q.shape != (len(values), 1, h, len(BANTHAM_LEVELS)):
        raise ValueError(f"unexpected Bantham forecast shape {q.shape}")
    quantiles = q[:, 0, h - 1, :]
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Bantham produced nonfinite quantiles")
    return np.sort(quantiles, axis=1)                     # rearrangement, as for Chronos-2


def bantham_dists(ch, h=1, size="1.2M", guided=True):
    """Bantham's 11 native levels through the fixed-bandwidth reconstruction."""
    try:
        source = np.asarray(ch if h == 1 else ch[:len(ch) - (h - 1)], dtype=np.float64)
        # the windows fs._ctx_batch builds, without torch (Bantham needs only numpy)
        n = len(source)
        contexts = np.stack([source[t - fs.CTX:t] for t in range(n - fs.TEST, n)])
        quantiles = bantham_quantiles_from_contexts(contexts, h=h, size=size, guided=guided)
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(BANTHAM_LEVELS, row, spacing_multiplier=spacing)
                for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  bantham failed: {e}", flush=True); return None


# Chronos-3 (Amazon, 2026-12-04; skaters #430), five sizes tiny/mini/small/base/large,
# Apache-2.0, package chronos-forecasting 3.0.0 (chronos3_requirements.lock; its own venv
# so the Chronos-2 venv is untouched). Native output: 103 quantile levels from 0.001 to
# 0.999. Switches stated: univariate input, no covariates, no text; cross_learning off so
# a row's forecast does not depend on its batch; clip_nonnegative and snap_integers off
# (signed changes). Vendor defaults kept: symmetric (sign-flip) averaging and context
# upsampling. Weights pinned to CHRONOS3_REVISIONS.
CHRONOS3_REVISIONS = {"tiny": "2e83f1493447", "mini": "5cb6b99d5bc3", "small": "807c03969daa",
                      "base": "82143e8cca06", "large": "7145d9f8c5e2"}
_chronos3 = {}


def chronos3_quantiles_from_contexts(contexts, h=1, size="base", all_steps=False):
    """Chronos-3's native quantiles at horizon ``h``: ``(levels, (n, Q))``, or with
    ``all_steps`` the full ``(levels, (n, h, Q))``."""
    import torch
    from chronos import Chronos3Pipeline
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    if size not in _chronos3:
        _chronos3[size] = Chronos3Pipeline.from_pretrained(
            f"amazon/chronos-3-{size}", revision=CHRONOS3_REVISIONS[size], device_map=DEVICE)
    pipe = _chronos3[size]
    levels = [round(float(q), 6) for q in pipe.quantiles]
    with torch.no_grad():
        out = pipe.predict(torch.from_numpy(values[:, None, :]), prediction_length=h,
                           batch_size=int(os.environ.get("CHRONOS3_BATCH", "64")),
                           cross_learning=False, clip_nonnegative=False, snap_integers=False)
    full = np.stack([np.asarray(fc, dtype=float)[0].T for fc in out])      # (n, h, Q)
    if full.shape != (len(values), h, len(levels)):
        raise ValueError(f"unexpected Chronos-3 forecast shape {full.shape}")
    if not np.all(np.isfinite(full)):
        raise ValueError("Chronos-3 produced nonfinite quantiles")
    full = np.sort(full, axis=2)                          # rearrangement, as for Chronos-2
    return levels, (full if all_steps else full[:, h - 1, :])


def chronos3_dists(ch, h=1, size="base"):
    """Chronos-3's 103 native levels through the fixed-bandwidth reconstruction."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = np.asarray(fs._ctx_batch(source))
        levels, quantiles = chronos3_quantiles_from_contexts(contexts, h=h, size=size)
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(levels, row, spacing_multiplier=spacing) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  chronos3 failed: {e}", flush=True); return None


# PathFM (Caltech and AWS, 2026-10; arXiv 2610.22358), a flow-matching
# generative head on Chronos-2 plumbing that draws whole sample paths. 300M;
# weights CC-BY-NC-4.0 (attribution, non-commercial), code CC-BY-NC-4.0 with
# Apache-2.0 and MIT parts. Package pathfm 0.1.0 from github.com/autogluon/PathFM
# at commit 8a3a42c (benchmarks/pathfm_requirements.lock; it pins torch 2.9.1
# and numpy 1.26.4); weights pinned to PATHFM_REVISION. Kept at the vendor's
# sampler (one distilled ODE step, seed 42); PATHFM_SAMPLES draws per forecast
# (default 100, the vendor default is 32, too few for 1% and 99% levels).
# Two arms share one draw: "kde" is the Silverman KDE every sampling arm uses
# (Sundial, NPTS, PyMC); "q21" takes the 21 standard levels from the samples
# and the fixed-bandwidth reconstruction the quantile models use (#420).
PATHFM_REPO = "autogluon/pathfm-300m"
PATHFM_REVISION = "7a365c501033584acae524dc5fb7331306cf7156"
_pathfm = None


def pathfm_samples_from_contexts(contexts, h=1):
    """PathFM sample paths at horizon ``h``, one row per context: ``(n, samples)``."""
    import torch
    from pathfm import PathFMPipeline

    global _pathfm
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("contexts must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("contexts contain nonfinite values")
    n_samples = int(os.environ.get("PATHFM_SAMPLES", "100"))
    if _pathfm is None:
        _pathfm = PathFMPipeline.from_pretrained(PATHFM_REPO, revision=PATHFM_REVISION, device=DEVICE,
                                                 num_samples=n_samples)
    paths = _pathfm.predict_samples(torch.from_numpy(values)[:, None, :], prediction_length=h)
    rows = [np.asarray(p, dtype=float)[0, :, h - 1] for p in paths]   # [channels, samples, horizon]
    out = np.stack(rows)
    if out.shape != (len(values), n_samples):
        raise ValueError(f"unexpected PathFM sample shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("PathFM produced nonfinite samples")
    return out


def pathfm_dists(ch, h=1, mode="kde"):
    """PathFM samples as benchmark ``Dist`` objects: ``"kde"`` (as Sundial) or
    ``"q21"`` (21 sample quantiles, fixed-bandwidth reconstruction)."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        samples = _memo_quantiles("pathfm", contexts, h,
                                  lambda: pathfm_samples_from_contexts(contexts, h=h))
        if mode == "kde":
            return [fs.sample_dist(row) for row in samples]
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(LEVELS21, np.quantile(row, LEVELS21), spacing_multiplier=spacing)
                for row in samples]
    except Exception as e:                                 # noqa: BLE001
        print(f"  pathfm failed: {e}", flush=True); return None


# Granite PatchTST-FM r2 (IBM, 2026-08), ~385M, OpenMDW-1.0. GIFT-Eval CRPS 0.467,
# the best open-weight entry. Pretraining: GiftEvalPretrain subset, KernelSynth,
# TSMixup outside GIFT's eval set, CauKer; FRED/M4 not stated.
PATCHTSTFM_REVISIONS = {"r2": "b125275f9204d37cbb81fe47b9cf5e08a521e829"}
_patchtstfm, _patchtstfm_memo = {}, {}


def patchtstfm_quantiles_from_contexts(contexts, h=1, version="r2"):
    """PatchTST-FM's native quantiles at horizon ``h``: ``(levels, array (n, q))``.

    Called on the model directly (``past_values`` (batch, T, 1)); the output
    ``quantile_outputs`` is (batch, q, horizon, 1) at ``config.quantile_levels``.
    One forward pass per (series, horizon, window) is memoised.
    """
    import torch
    from tsfm_public import PatchTSTFMForPrediction
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (version, h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _patchtstfm_memo:
        return _patchtstfm_memo[key]
    if version not in _patchtstfm:
        m = PatchTSTFMForPrediction.from_pretrained(
            f"ibm-granite/granite-timeseries-patchtst-fm-{version}", revision=PATCHTSTFM_REVISIONS[version])
        _patchtstfm[version] = m.to(DEVICE).eval()
    model = _patchtstfm[version]
    levels = [float(q) for q in model.config.quantile_levels]
    with torch.no_grad():
        out = model(past_values=torch.from_numpy(values).unsqueeze(-1).to(DEVICE),
                    prediction_length=h, return_dict=True)
    q = np.asarray(out.quantile_outputs.detach().cpu().numpy(), dtype=float)
    if q.shape != (len(values), len(levels), h, 1):
        raise ValueError(f"unexpected PatchTST-FM quantile shape {q.shape}")
    q = q[:, :, h - 1, 0]
    if not np.all(np.isfinite(q)):
        raise ValueError("PatchTST-FM produced nonfinite quantiles")
    if np.any(np.diff(q, axis=1) < 0.0):
        raise ValueError("PatchTST-FM produced crossing quantiles")
    _patchtstfm_memo.clear(); _patchtstfm_memo[key] = (levels, q)
    return levels, q


def _native_or_decile_dists(levels, quantiles, arm="q9", recon=None):
    """Dists for a model with a dense native quantile grid. ``arm="native"``:
    every level through the fixed-bandwidth reconstruction (the fair arm, as
    Kumo q99 / Timestral q21); ``"q9"``: the nine deciles with ``quantile_dist``
    (tight) or ``recon`` (generous), comparable with the nine-decile models."""
    if arm == "native":
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [fixed_bandwidth_quantile_dist(levels, row, spacing_multiplier=spacing) for row in quantiles]
    idx = [min(range(len(levels)), key=lambda i: abs(levels[i] - p)) for p in LEVELS9]
    if any(abs(levels[i] - p) > 1e-6 for i, p in zip(idx, LEVELS9)):
        raise ValueError("native levels do not include the nine deciles")
    rec = recon or fs.quantile_dist
    return [rec(LEVELS9, np.asarray(row)[idx]) for row in quantiles]


def patchtstfm_dists(ch, h=1, version="r2", arm="q9", recon=None):
    """PatchTST-FM: ``arm="q99"`` native levels, ``"q9"`` nine deciles."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = patchtstfm_quantiles_from_contexts(fs._ctx_batch(source), h=h, version=version)
        return _native_or_decile_dists(levels, quantiles, "native" if arm == "q99" else "q9", recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  patchtstfm failed: {e}", flush=True); return None


# Tabby-Pretrain (Huawei Paris Noah's Ark, 2026-09), ~146M, CC BY-NC 4.0: encoder-only
# patch transformer, 99 monotone quantiles. The prompt-tuned "Tabby" is a separate
# model (foundationalprediction #4) and is not this arm.
TABBY_REVISIONS = {"Pretrain": "b26c277bf96087712ea3ae65740947ffe276ae61"}
_tabby, _tabby_memo = {}, {}


def tabby_quantiles_from_contexts(contexts, h=1, variant="Pretrain"):
    """Tabby's 99 native quantiles at horizon ``h``: ``(levels, array (n, 99))``,
    via the official ``PatchTSTFMPredictor`` (fp32 on CPU). Memoised per window."""
    from huggingface_hub import snapshot_download
    from tabby.predictor import PatchTSTFMPredictor
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (variant, h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _tabby_memo:
        return _tabby_memo[key]
    if (variant, h) not in _tabby:
        path = snapshot_download(f"paris-noah/Tabby-{variant}", revision=TABBY_REVISIONS[variant])
        _tabby[(variant, h)] = PatchTSTFMPredictor(
            checkpoint=path, prediction_length=h, device=DEVICE, precision="fp32",
            quantile_levels=LEVELS99)
    pred = _tabby[(variant, h)]
    q = np.asarray(pred._forecast_flat([row for row in values]), dtype=float)
    if q.shape != (len(values), h, len(LEVELS99)):
        raise ValueError(f"unexpected Tabby forecast shape {q.shape}")
    q = q[:, h - 1, :]
    if not np.all(np.isfinite(q)):
        raise ValueError("Tabby produced nonfinite quantiles")
    if np.any(np.diff(q, axis=1) < 0.0):
        raise ValueError("Tabby produced crossing quantiles")
    _tabby_memo.clear(); _tabby_memo[key] = (list(LEVELS99), q)
    return list(LEVELS99), q


# Yug (Birla AI Labs, 2026-10), 271.8M, code Apache-2.0, weights CC BY-NC 4.0.
# Nine quantiles estimated from sampled trajectories: num_samples=100 (the package
# default) and seed=0, recorded here because both change the band. ``freq`` selects
# a learned embedding, so it is set from the corpus.
YUG_REVISION = "ec5375888b672e334e8a258ce03d7e57fcfbb610"
YUG_SAMPLES, YUG_SEED = 100, 0
_yug, _yug_memo = {}, {}


def _corpus_freq():
    c = os.environ.get("ARM_CORPUS", "")
    return {"monthly": "ME", "weekly": "W", "m4-hourly": "h"}.get(c, "D")


def yug_quantiles_from_contexts(contexts, h=1):
    """Yug's nine quantiles at horizon ``h``: ``(levels, array (n, 9))``."""
    from yug import YugPipeline
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    freq = _corpus_freq()
    key = (h, freq, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _yug_memo:
        return _yug_memo[key]
    if "pipe" not in _yug:
        _yug["pipe"] = YugPipeline.from_pretrained("birlaailabs/yug", revision=YUG_REVISION, device_map=DEVICE)
    fc = _yug["pipe"].predict(values, prediction_length=h, freq=freq,
                              num_samples=YUG_SAMPLES, seed=YUG_SEED)
    levels = [float(q) for q in fc.quantile_levels]
    q = np.asarray(fc.values, dtype=float)                 # (n, q, h)
    if q.shape != (len(values), len(levels), h):
        raise ValueError(f"unexpected Yug forecast shape {q.shape}")
    q = q[:, :, h - 1]
    if not np.all(np.isfinite(q)):
        raise ValueError("Yug produced nonfinite quantiles")
    if np.any(np.diff(q, axis=1) < 0.0):
        raise ValueError("Yug produced crossing quantiles")
    _yug_memo.clear(); _yug_memo[key] = (levels, q)
    return levels, q


def yug_dists(ch, h=1, recon=None):
    """Yug's nine quantiles: ``quantile_dist`` (tight) or ``recon`` (generous)."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = yug_quantiles_from_contexts(fs._ctx_batch(source), h=h)
        rec = recon or fs.quantile_dist
        return [rec(levels, row) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  yug failed: {e}", flush=True); return None


# CITRAS-FM (Hitachi, EUSIPCO 2026), 7M, weights CC BY-NC-SA 4.0; package from
# github.com/hitachi-ais/citras-fm (not on PyPI). ``forecast`` takes one target
# array and treats a 2-D input as several target variables, so each context
# window is a separate call.
CITRAS_REVISION = "8633940936e1a401aa9d97d92cc0784fd6129ca6"
_citras, _citras_memo = {}, {}


def citras_quantiles_from_contexts(contexts, h=1):
    """CITRAS-FM's nine quantiles at horizon ``h``: ``(levels, array (n, 9))``."""
    import torch
    from citras_fm import CitrasFM
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _citras_memo:
        return _citras_memo[key]
    if "m" not in _citras:
        _citras["m"] = CitrasFM.from_pretrained("hitachi-nlp/citras-fm", revision=CITRAS_REVISION).eval()
    model = _citras["m"]
    levels = [float(q) for q in model.quantiles]
    rows = []
    with torch.no_grad():
        for row in values:
            _, q = model.forecast(row, horizon=h)
            q = np.asarray(q.detach().cpu().numpy() if hasattr(q, "detach") else q, dtype=float)
            if q.shape != (h, len(levels)):
                raise ValueError(f"unexpected CITRAS-FM quantile shape {q.shape}")
            rows.append(q[h - 1])
    q = np.stack(rows)
    if not np.all(np.isfinite(q)):
        raise ValueError("CITRAS-FM produced nonfinite quantiles")
    if np.any(np.diff(q, axis=1) < 0.0):
        raise ValueError("CITRAS-FM produced crossing quantiles")
    _citras_memo.clear(); _citras_memo[key] = (levels, q)
    return levels, q


def citras_dists(ch, h=1, recon=None):
    """CITRAS-FM's nine quantiles: ``quantile_dist`` (tight) or ``recon`` (generous)."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = citras_quantiles_from_contexts(fs._ctx_batch(source), h=h)
        rec = recon or fs.quantile_dist
        return [rec(levels, row) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  citras failed: {e}", flush=True); return None


# TS-ICL (EDF, 2026-06), checkpoint tsicl-v1.ckpt, licence "other" (non-commercial
# per the card). 99 trained levels 0.01..0.99. Its public ``quantile_levels`` check
# multiplies by 100 and tests exact float membership, so some levels (0.07) can
# never be requested; the index lookup is replaced by "all trained levels".
TSICL_REVISION = "19c94031439fb31f36ce395088ee50a6762d3774"
# TS-ICL v2 (EDF, 2026-12-08; arXiv:2612.13610): 38.9M network, tsicl 0.3.0, same
# 99-level head. v2's post-processing guesses non-negativity and integer data from
# the context; both are switched off because the inputs are signed change series.
TSICL2_REVISION = "9e2469fded6df5bc8a54164019c94be1288d8b55"
_tsicl, _tsicl_memo = {}, {}


def tsicl_quantiles_from_contexts(contexts, h=1, version=1):
    """TS-ICL's 99 native quantiles at horizon ``h``: ``(levels, array (n, 99))``."""
    import torch
    from huggingface_hub import hf_hub_download
    from tsicl import TSICL
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (version, h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _tsicl_memo:
        return _tsicl_memo[key]
    if "m" not in _tsicl:
        if version == 2:
            path = hf_hub_download("taharnbl/TS-ICL", "tsicl-v2.ckpt", revision=TSICL2_REVISION)
        else:
            path = hf_hub_download("taharnbl/TS-ICL", "tsicl-v1.ckpt", revision=TSICL_REVISION)
        m = TSICL(model_path=path)
        t = m.forecaster.tf_icl
        n = int(t.nb_quantiles)
        m._get_quantile_indices = lambda _levels, n=n: list(range(n))
        _tsicl["m"] = m
        _tsicl["levels"] = [round(float(x), 6) for x in np.linspace(t.start_quantile, t.end_quantile, n)]
    m, levels = _tsicl["m"], _tsicl["levels"]
    extra = dict(clip_nonnegative=False, integer_round=False) if version == 2 else {}
    _, q = m.forecast(torch.from_numpy(values), prediction_length=h, quantile_levels=[0.5] * len(levels),
                      device=torch.device(DEVICE), squeeze_output=False, **extra)
    q = np.asarray(q.detach().cpu().numpy() if hasattr(q, "detach") else q, dtype=float)
    q = q.reshape(len(values), -1, len(levels))[:, h - 1, :]
    if not np.all(np.isfinite(q)):
        raise ValueError("TS-ICL produced nonfinite quantiles")
    # TS-ICL's 99 levels can cross (1 of 3 smoke series); monotone rearrangement
    # (sorting, Chernozhukov et al. 2010) keeps the series scored rather than dropped.
    q = np.sort(q, axis=1)
    _tsicl_memo.clear(); _tsicl_memo[key] = (levels, q)
    return levels, q


def tsicl_dists(ch, h=1, arm="q9", recon=None, version=1):
    """TS-ICL: ``arm="q99"`` native levels (fair), ``"q9"`` nine deciles."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = tsicl_quantiles_from_contexts(fs._ctx_batch(source), h=h, version=version)
        return _native_or_decile_dists(levels, quantiles, "native" if arm == "q99" else "q9", recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  tsicl failed: {e}", flush=True); return None


# Fit2Mix (CAS ICT, 2026-12-04; arXiv:2612.04974; MIT; Oryxo/Fit2Mix @ 765fbcb):
# a 2,430-parameter readout mixing up to 34 operators fitted on the visible
# context. Point forecasts only, so it is scored through laplace on its residuals
# ("Fit2Mix~lap"); the point forecast enters as a zero-width Dist used only for
# location. Seasonality is the panel's calendar period.
_FIT2MIX_SEASON = {"daily": 5, "weekly": 52, "monthly": 12, "m4-hourly": 24, "hourly-mix": 24}
_fit2mix = {}


def fit2mix_point_dists(ch, h=1):
    """TEST point forecasts from Fit2Mix as zero-width Dists, h steps ahead."""
    try:
        from fit2mix import Fit2Mix
        if "m" not in _fit2mix:
            _fit2mix["m"] = Fit2Mix()
        m = _fit2mix["m"]
        arm = os.environ.get("ARM_CORPUS", "daily")
        season = _FIT2MIX_SEASON.get(arm) or _FIT2MIX_SEASON.get(arm.split("-")[0], 1)
        source = np.asarray(ch if h == 1 else ch[:len(ch) - (h - 1)], dtype=float)
        n, out = len(source), []
        for t in range(n - fs.TEST, n):
            f = np.asarray(m.predict(source[t - fs.CTX:t], horizon=h, seasonality=season), dtype=float)
            if not np.isfinite(f[h - 1]):
                raise ValueError("Fit2Mix produced a nonfinite forecast")
            out.append(Dist([(1.0, float(f[h - 1]), 0.0)]))
        return out
    except Exception as e:                                 # noqa: BLE001
        print(f"  fit2mix failed: {e}", flush=True); return None


# Fluxa (aira-holding, 2026-12-10; makoeppel/fluxa @ 5febd7a, qkerasV3 foundation-model @
# 50cc622; Apache-2.0): 6K / 30K-parameter Timestral-architecture students trained on
# pinball loss, no teacher. Three quantiles (0.1, 0.5, 0.9), 256 context steps, 64 ahead.
# The study's 128-step context is left-padded to 256 with its first value. The density
# is the wide reconstruction used for the nine-decile models, here from three levels.
FLUXA_REVISIONS = {"6K": "062be0cf129711668a030936cc5729a867adc22f",
                   "30K": "73df5dd9b5c1827678ce6636d1c5f031cb2b21a4"}
_fluxa = {}


def fluxa_dists(ch, h=1, size="30K", quantized=False):
    """Fluxa's three quantiles at horizon ``h`` through the wide reconstruction."""
    try:
        from huggingface_hub import snapshot_download
        from fluxa import zeroshot as zs
        key = (size, quantized)
        if key not in _fluxa:
            run_dir = snapshot_download(f"aira-holding/Fluxa-{size}", revision=FLUXA_REVISIONS[size])
            _fluxa[key] = zs.student_forecaster(run_dir, quantized=quantized)
        f = _fluxa[key]
        source = np.asarray(ch if h == 1 else ch[:len(ch) - (h - 1)], dtype=np.float32)
        n = len(source)
        ctx = np.stack([source[t - fs.CTX:t] for t in range(n - fs.TEST, n)])
        need = f.ctx or ctx.shape[1]
        if ctx.shape[1] < need:
            ctx = np.concatenate([np.repeat(ctx[:, :1], need - ctx.shape[1], axis=1), ctx], axis=1)
        q = np.asarray(f(ctx), dtype=float)[:, h - 1, :]          # (n, 3) at levels 0.1, 0.5, 0.9
        if not np.all(np.isfinite(q)):
            raise ValueError("Fluxa produced nonfinite quantiles")
        q = np.sort(q, axis=1)
        return [_wide_recon()([0.1, 0.5, 0.9], row) for row in q]
    except Exception as e:                                 # noqa: BLE001
        print(f"  fluxa failed: {e}", flush=True); return None


# Kairos (2025-09, Apache-2.0): 10M/23M/50M, nine deciles, trained on PreSTS.
# Vendor defaults kept (average_with_flipped_input=True) except the post-processing
# that would truncate a signed change series (preserve_positivity=False).
KAIROS_REVISIONS = {"50m": "b788434dd95f9893be002e6858bfb2afb0e3f360"}
_kairos, _kairos_memo = {}, {}


def kairos_quantiles_from_contexts(contexts, h=1, size="50m"):
    """Kairos's nine deciles at horizon ``h``: ``(levels, array (n, 9))``."""
    import torch
    from tsfm.model.kairos import AutoModel
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (size, h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _kairos_memo:
        return _kairos_memo[key]
    if size not in _kairos:
        _kairos[size] = AutoModel.from_pretrained(
            f"mldi-lab/Kairos_{size}", trust_remote_code=True, revision=KAIROS_REVISIONS[size]).to(DEVICE).eval()
    model = _kairos[size]
    levels = [float(q) for q in model.config.quantiles]
    with torch.no_grad():
        out = model(past_target=torch.from_numpy(values).to(DEVICE), prediction_length=h, generation=True,
                    preserve_positivity=False, average_with_flipped_input=True)
    q = np.asarray(out["prediction_outputs"].detach().cpu().numpy(), dtype=float)
    if q.shape != (len(values), len(levels), h):
        raise ValueError(f"unexpected Kairos forecast shape {q.shape}")
    q = q[:, :, h - 1]
    if not np.all(np.isfinite(q)):
        raise ValueError("Kairos produced nonfinite quantiles")
    q = np.sort(q, axis=1)          # monotone rearrangement if the flip average crosses
    _kairos_memo.clear(); _kairos_memo[key] = (levels, q)
    return levels, q


def kairos_dists(ch, h=1, size="50m", recon=None):
    """Kairos's nine deciles: ``quantile_dist`` (tight) or ``recon`` (generous)."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = kairos_quantiles_from_contexts(fs._ctx_batch(source), h=h, size=size)
        rec = recon or fs.quantile_dist
        return [rec(levels, row) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  kairos failed: {e}", flush=True); return None


# Timer-S1 (Tsinghua / ByteDance, 2026-04, Apache-2.0): MoE, 8.3B total / 0.75B
# active, nine deciles. Loaded in bfloat16 on CPU (float32 needs ~33 GB per worker);
# outputs are cast to float64 before reconstruction. GIFT-Eval CRPS 0.485.
TIMERS1_REVISION = "8911430cc7f32add5c8913afe12e3b05742f5bb2"
_timers1, _timers1_memo = {}, {}


def timers1_quantiles_from_contexts(contexts, h=1):
    """Timer-S1's nine deciles at horizon ``h``: ``(levels, array (n, 9))``."""
    import torch
    from transformers import AutoModelForCausalLM
    values = np.ascontiguousarray(contexts, dtype=np.float32)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("contexts must be a finite two-dimensional array")
    key = (h, fs.TEST, hashlib.sha1(values.tobytes()).hexdigest())
    if key in _timers1_memo:
        return _timers1_memo[key]
    if "m" not in _timers1:
        _timers1["m"] = AutoModelForCausalLM.from_pretrained(
            "bytedance-research/Timer-S1", trust_remote_code=True, revision=TIMERS1_REVISION,
            torch_dtype=torch.bfloat16).to(DEVICE).eval()
    model = _timers1["m"]
    with torch.no_grad():
        out = model.generate(torch.from_numpy(values).to(model.dtype).to(DEVICE), max_new_tokens=h, revin=True)
    q = np.asarray(out.float().cpu().numpy(), dtype=float)
    if q.shape != (len(values), len(LEVELS9), h):
        raise ValueError(f"unexpected Timer-S1 forecast shape {q.shape}")
    q = q[:, :, h - 1]
    if not np.all(np.isfinite(q)):
        raise ValueError("Timer-S1 produced nonfinite quantiles")
    q = np.sort(q, axis=1)          # monotone rearrangement (none seen in the smoke test)
    _timers1_memo.clear(); _timers1_memo[key] = (list(LEVELS9), q)
    return list(LEVELS9), q


def timers1_dists(ch, h=1, recon=None):
    """Timer-S1's nine deciles: ``quantile_dist`` (tight) or ``recon`` (generous)."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = timers1_quantiles_from_contexts(fs._ctx_batch(source), h=h)
        rec = recon or fs.quantile_dist
        return [rec(levels, row) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  timers1 failed: {e}", flush=True); return None


def tabby_dists(ch, h=1, variant="Pretrain", arm="q9", recon=None):
    """Tabby: ``arm="q99"`` native levels (fair), ``"q9"`` nine deciles."""
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        levels, quantiles = tabby_quantiles_from_contexts(fs._ctx_batch(source), h=h, variant=variant)
        return _native_or_decile_dists(levels, quantiles, "native" if arm == "q99" else "q9", recon)
    except Exception as e:                                 # noqa: BLE001
        print(f"  tabby failed: {e}", flush=True); return None


_Q9_IN_21 = [LEVELS21.index(p) for p in LEVELS9]


def timestral_dists(ch, h=1, size="28M", levels="q9"):
    """Timestral native quantiles reconstructed as benchmark ``Dist`` objects.

    ``levels="q9"`` keeps the nine deciles and the TiRex-2 reconstruction, so
    the arm is comparable with the other quantile models; ``"q21"`` feeds all
    21 levels (1% to 99%) to the same fixed-bandwidth reconstruction.
    """
    try:
        source = ch if h == 1 else ch[:len(ch) - (h - 1)]
        contexts = fs._ctx_batch(source)
        quantiles = timestral_quantiles_from_contexts(contexts, h=h, size=size)
        spacing = float(os.environ.get("FM_Q_SPACING", "0.5"))
        if levels == "q9":
            return [fixed_bandwidth_quantile_dist(
                LEVELS9, row[_Q9_IN_21], spacing_multiplier=spacing
            ) for row in quantiles]
        return [fixed_bandwidth_quantile_dist(
            LEVELS21, row, spacing_multiplier=spacing
        ) for row in quantiles]
    except Exception as e:                                 # noqa: BLE001
        print(f"  timestral failed: {e}", flush=True); return None


_flowstate = None
def flowstate_dists(ch, h=1, recon=None):
    """flowstate (IBM research checkpoint, SSM + functional-basis decoder):
    9-quantile output -> smoothed-mixture Dist."""
    global _flowstate
    try:
        import torch
        from tsfm_public.models.flowstate import FlowStateForPrediction
        if _flowstate is None:
            _flowstate = FlowStateForPrediction.from_pretrained(
                "ibm-research/flowstate", revision="r1.1").to(DEVICE).eval()
        src = ch if h == 1 else ch[:len(ch) - (h - 1)]
        ctx = fs._ctx_batch(src).to(DEVICE).unsqueeze(-1)  # [TEST, CTX, 1]
        with torch.no_grad():
            out = _flowstate(past_values=ctx, prediction_length=h)
        q = out.quantile_outputs.float().cpu().numpy()     # [TEST, 9, h, 1]
        q = q[:, :, h - 1, 0]                              # [TEST, 9] at horizon h
        rec = recon or fs.quantile_dist
        return [rec(LEVELS9, q[i]) for i in range(len(q))]
    except Exception as e:                                 # noqa: BLE001
        print(f"  flowstate failed: {e}", flush=True); return None


_tabpfn = None
def tabpfn_dists(ch, h=1):
    """TabPFN-TS (Prior Labs, in-context Bayesian): 9-quantile head -> Dist.
    Needs TABPFN_TOKEN (one-time license acceptance) for LOCAL weights; runs
    offline thereafter. Built with PriorLabs-TabPFN. One-step only for now."""
    if h != 1:
        print("  tabpfn: multi-horizon not implemented; skipping", flush=True)
        return None
    global _tabpfn
    try:
        import pandas as pd
        from tabpfn_time_series import (TabPFNTSPipeline, TabPFNMode,
                                        TimeSeriesDataFrame)
        from tabpfn_time_series.features import RunningIndexFeature
        if _tabpfn is None:
            _tabpfn = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL,
                                       temporal_features=[RunningIndexFeature()])
        n = len(ch); start = n - TEST
        base = pd.Timestamp("2000-01-01")
        crows, frows = [], []
        for k, t in enumerate(range(start, n)):
            win = ch[t - CTX:t]
            ts = pd.date_range(base, periods=CTX, freq="D")
            crows.extend((f"w{k}", ts[j], float(win[j])) for j in range(CTX))
            frows.append((f"w{k}", ts[-1] + pd.Timedelta(days=1), float("nan")))
        cdf = TimeSeriesDataFrame(pd.DataFrame(
            crows, columns=["item_id", "timestamp", "target"]
        ).set_index(["item_id", "timestamp"]))
        fdf = TimeSeriesDataFrame(pd.DataFrame(
            frows, columns=["item_id", "timestamp", "target"]
        ).set_index(["item_id", "timestamp"]))
        pred = _tabpfn.predict(cdf, fdf, quantiles=LEVELS9)
        qcols = [c for c in pred.columns if str(c).replace(".", "").isdigit()
                 or c in LEVELS9]
        out = [None] * TEST
        for k in range(TEST):
            row = pred.loc[f"w{k}"]
            vals = [float(row[c].iloc[0]) for c in LEVELS9]
            out[k] = fs.quantile_dist(LEVELS9, vals)
        return out
    except Exception as e:                                 # noqa: BLE001
        print(f"  tabpfn failed: {e}", flush=True); return None


# ------------------------------------------------------------------ calibration sandwich
# The coverage table showed the foundation models are sharp but OVER-CONFIDENT
# (90% intervals cover ~0.66-0.86), while laplace is well-calibrated (~0.90). So
# recalibrate the model with laplace by averaging their predictive QUANTILE
# functions per step (Vincentization): this widens the over-tight model intervals
# toward laplace's calibrated spread while keeping the model's center/shape where
# it is sharper (seasonal). Both sub-predictives are computed on the identical
# window in the model's own venv (laplace is pure-skaters). The combined Dist is
# rebuilt from the averaged quantiles via the same quantile_dist helper.
_VLEVELS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]


def vincentize(dists_a, dists_b):
    """Per-step quantile-averaged combination of two per-step Dist lists."""
    if dists_a is None or dists_b is None:
        return None
    out = []
    for da, db in zip(dists_a, dists_b):
        qa = np.array([da.quantile(p) for p in _VLEVELS])
        qb = np.array([db.quantile(p) for p in _VLEVELS])
        out.append(fs.quantile_dist(_VLEVELS, 0.5 * (qa + qb)))
    return out


def _sandwich(fm_fn, h=1):
    """Arm = quantile-average of a foundation model with laplace, same window."""
    def run(ch):
        return vincentize(fm_fn(ch, h), laplace_dists(ch, h))
    return run


# ------------------------------------------------------------------ adaptive residual sandwich
# The static blend borrows laplace's AVERAGE width; it can't track calibration
# that waxes and wanes. This instead uses the FM only for LOCATION and lets
# laplace model the residual (y - FM_median) online: laplace's scale adapts to
# volatility clustering and its GPD tails are calibrated, so the interval width
# breathes with the conditional uncertainty. The FM is run over an extended
# window (target + warmup) so laplace has residual history and the scored steps
# still align exactly with every other arm's last TEST steps.
_RESID_WARM = int(os.environ.get("FM_RESID_WARM", "128"))

_fm_memo = {}
def _memoized(fm_fn, tag):
    """Wrap a base forecaster so repeated calls on the same series, horizon
    and window length return the same forecasts without re-running the
    model. The sandwich arms of one base (+lap and &lap on the scored window,
    ~lap and @lap on the warm-up-extended window) then cost one model run
    each per window instead of four. Keyed on the live foundation_study.TEST
    because ~lap/@lap lengthen it temporarily."""
    def run(ch, h=1):
        key = (tag, h, fs.TEST, hashlib.sha1(np.asarray(ch, float).tobytes()).hexdigest())
        if key not in _fm_memo:
            if len(_fm_memo) >= 4:
                _fm_memo.clear()
            _fm_memo[key] = fm_fn(ch, h)
        return _fm_memo[key]
    return run


def _wide_recon():
    return __import__("nozzles").nozzle_wide


# the fair bases (#269/#282/#287): native 21 levels or the generous reconstruction
_FAIR_BASES = {
    "Timestral-209M(q21)": lambda ch, h=1: timestral_dists(ch, h, "209M", "q21"),
    "t0-gamma(q21)":       lambda ch, h=1: t0_dists(ch, h, "q21"),
    "TimesFM3(wide)":      lambda ch, h=1: fs.timesfm3_dists(ch, h, recon=_wide_recon()),
    "TimesFM(wide)":       lambda ch, h=1: fs.timesfm_dists(ch, h, recon=_wide_recon()),
    "TiRex(wide)":         lambda ch, h=1: tirex_dists(ch, h, recon=_wide_recon()),
    "Chronos(wide)":       lambda ch, h=1: fs.chronos_dists(ch, h, recon=_wide_recon()),
}


def _fair_sandwiches(h):
    """The four sandwich arms on every fair base: '<base>+lap' (quantile
    average), '<base>~lap' (FM location, laplace residual scale), '<base>@lap'
    (PIT recalibration) and '<base>&lap' (online portfolio)."""
    out = {}
    for name, fn in _FAIR_BASES.items():
        base = _memoized(fn, name)
        out[name + "+lap"] = _sandwich(base, h)
        out[name + "~lap"] = _resid_sandwich(base, h)
        out[name + "@lap"] = pit_sandwich(base, h)
        out[name + "&lap"] = portfolio_sandwich(base, h=h)
    return out


def _resid_sandwich(fm_fn, h=1):
    """Arm = FM location + laplace on the FM residual stream (adaptive scale)."""
    def run(ch):
        target = TEST                       # stable scored-window length
        old = fs.TEST
        try:
            fs.TEST = target + _RESID_WARM  # FM forecasts the extended window
            fmx = fm_fn(ch, h)
        finally:
            fs.TEST = old
        if fmx is None or len(fmx) < target + _RESID_WARM:
            return None
        locs = [d.quantile(0.5) for d in fmx]
        ext = len(ch) - (target + _RESID_WARM)
        resid = [ch[ext + i] - locs[i] for i in range(len(locs))]
        # Residual r_j is observed at target time j; the forecast for target i
        # was issued at i-h, so its residual model may only see r_{<=i-h}.
        preds = _hstep_predictives(resid, h); out = []
        for i in range(_RESID_WARM, len(resid)):
            base = preds[i]; loc = locs[i]
            out.append(fs.quantile_dist(_VLEVELS,
                                        [loc + base.quantile(p) for p in _VLEVELS]))
        return out
    return run


# ------------------------------------------------------------------ PIT recalibration sandwich
# Keep the FM's FULL predictive (scale and shape), fix only its calibration.
# Transform the observation through the FM's own CDF into normal-score space,
#   z_t = Phi^{-1}(F_t(y_t)),
# which is iid N(0,1) exactly when the FM is calibrated. Let laplace predict that
# z-series (its home turf) -> predictive G_t for z_t. Invert back through the FM
# CDF: the recalibrated p-quantile of y is F_t^{-1}(Phi(G_t^{-1}(p))). If the FM
# is calibrated, laplace learns z~N(0,1) and this passes the FM through unchanged;
# where the FM is over-confident, laplace's wider z-predictive widens it; when the
# miscalibration waxes and wanes, laplace's online scale tracks it. This is the
# "take their CDF, predict in the middle, go back" sandwich.
_PITLEVELS = [0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
              0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99]


def pit_sandwich(fm_fn, h=1):
    """Arm = laplace recalibration of the FM in its own PIT/normal-score space."""
    def run(ch):
        target = TEST
        old = fs.TEST
        try:
            fs.TEST = target + _RESID_WARM
            fmx = fm_fn(ch, h)
        finally:
            fs.TEST = old
        if fmx is None or len(fmx) < target + _RESID_WARM:
            return None
        ext = len(ch) - (target + _RESID_WARM)
        # z_j = Phi^{-1}(F_j(y_j)) matures when y_j arrives. The FM forecast for
        # target i was issued at i-h, so G must be laplace's h-step predictive
        # from z_{<=i-h}, not a one-step predictive fed z_{i-1} (#273).
        z = [_nppf(min(max(fd.cdf(ch[ext + i]), 1e-6), 1 - 1e-6))
             for i, fd in enumerate(fmx)]
        preds = _hstep_predictives(z, h); out = []
        for i in range(_RESID_WARM, len(fmx)):
            fd = fmx[i]; G = preds[i]
            yq = [fd.quantile(min(max(_ncdf(G.quantile(p)), 1e-6), 1 - 1e-6))
                  for p in _PITLEVELS]
            yq = list(np.maximum.accumulate(yq))     # numerical monotonicity
            out.append(fs.quantile_dist(_PITLEVELS, yq))
        return out
    return run


# ------------------------------------------------------------------ never-worse portfolio
# laplace's trunk combines candidates by their MEANS only (the leaf re-supplies
# scale), so an FM added there would lose its shape again. To keep the FM's full
# distribution AND make laplace strictly-not-worse, combine at the DISTRIBUTION
# level: a long-only online portfolio of {plain laplace, PIT-recalibrated FM},
# weights updated by each component's realized log-score (geometric forgetting).
# Because plain laplace is always a component, the portfolio converges to it
# wherever the FM adds nothing, and tilts toward the FM where it helps.
def mix_dists(dists, w):
    """Weighted-CDF mixture of arbitrary Dists (works for SplicedDist too, which
    exposes cdf/quantile but not .components), rebuilt as a quantile_dist on the
    standard grid. F_mix(y) = sum_i w_i F_i(y); invert per level by bisection."""
    lo = min(d.quantile(0.001) for d in dists)
    hi = max(d.quantile(0.999) for d in dists)
    if not (hi > lo):
        hi = lo + 1e-9
    qs = []
    for p in _PITLEVELS:
        a, b = lo, hi
        for _ in range(40):
            mid = 0.5 * (a + b)
            if sum(wi * d.cdf(mid) for wi, d in zip(w, dists)) < p:
                a = mid
            else:
                b = mid
        qs.append(0.5 * (a + b))
    return fs.quantile_dist(_PITLEVELS, list(np.maximum.accumulate(qs)))


_LAP_PRIOR = float(os.environ.get("PORT_LAP_PRIOR", "2.0"))


def portfolio_sandwich(fm_fn, forget=0.98, eta=0.8, lap_prior=None, h=1):
    """Arm = distribution-level long-only log-score portfolio of laplace and the
    PIT-recalibrated FM. laplace is the trusted incumbent: the weights start
    tilted to it (``lap_prior`` log-units) so the FM must EARN weight through
    realized log-score before it shifts the blend. This removes the finite-window
    drag on strata where laplace dominates (e.g. daily:econ) while still letting
    a genuinely-better FM take over fast (seasonal). Never worse than plain
    laplace in the limit; near-never-worse in the window with the prior."""
    pit = pit_sandwich(fm_fn, h)
    prior = _LAP_PRIOR if lap_prior is None else lap_prior

    def run(ch):
        lap = laplace_dists(ch, h)
        rec = pit(ch)
        if rec is None or len(lap) != len(rec):
            return None
        y = ch[len(ch) - TEST:]
        # Both components forecast y[i] from information at i-h, so the weights
        # mixing them must be those that stood at i-h: snap[k] holds the
        # log-weights after scoring y[<k] (#273).
        lw = [prior, 0.0]; snap = []; out = []
        for i in range(len(lap)):
            snap.append(list(lw))
            k = i - h + 1
            lwi = snap[k] if k >= 0 else [prior, 0.0]
            m = max(lwi); w = [math.exp(x - m) for x in lwi]; tot = sum(w)
            w = [x / tot for x in w]
            out.append(mix_dists([lap[i], rec[i]], w))       # predict y[i] from y[<=i-h]
            for j, d in enumerate((lap[i], rec[i])):          # then learn from y[i]
                lp = d.logpdf(float(y[i]))
                lp = 20.0 if lp > 20.0 else (-20.0 if not (lp >= -20.0) else lp)
                lw[j] = forget * lw[j] + eta * lp
        return out
    return run


# Foundation registry (Chronos / TimesFM reused from foundation_study). The
# "+lap" arms are the laplace-calibrated sandwiches of the sharp quantile models.
# make_registry(h) builds the same roster at forecast horizon h (h=1 = the
# canonical one-step study). Every adapter and sandwich takes an h that defaults
# to 1, so REGISTRY (h=1) is byte-for-byte the original behaviour.
# ---- NPTS: the training-free distributional baseline the field ships but omits -
# GluonTS and AutoGluon both ship NPTS, and both are imported by the benchmarks
# that omit it. It resamples past values under a recency kernel, so it is
# distributional by construction and needs no fitting.
def npts_dists(ch, h=1):
    """TEST per-step predictives from GluonTS NPTS on the change series.

    Seasonality is off: these are one-step changes, where a seasonal index over
    the raw clock has no meaning. The predictive is a weighted resample of past
    changes, converted by the same sample_dist every sampling arm uses.
    """
    try:
        import numpy as _np
        import pandas as _pd
        from gluonts.model.npts import NPTSPredictor
    except Exception:                                  # noqa: BLE001
        return None
    ch = _np.asarray(ch, float)
    n = len(ch)
    lo = n - fs.TEST
    if lo < 8:
        return None
    pred = NPTSPredictor(prediction_length=h, use_seasonal_model=False,
                         use_default_time_features=False)
    idx0 = _pd.Period("2000-01-01", freq="D")
    out = []
    for j in range(lo, n):
        # the h-step forecast for y[j] is issued at origin j-h+1 (as laplace_dists and
        # the foundation-model arms do); the history ends there, not at j
        o = j - h + 1
        if o < 8:
            return None
        hist = ch[max(0, o - fs.CTX):o]
        ts = _pd.Series(hist, index=_pd.period_range(idx0, periods=len(hist), freq="D"))
        try:
            fc = pred.predict_time_series(ts, num_samples=500)
        except Exception:                              # noqa: BLE001
            return None
        # fc.samples is (num_samples, prediction_length): take horizon h-1 across
        # all sample paths. (The former reshape(h, -1)[h-1] mixed paths for h > 1.)
        samp = _np.asarray(fc.samples, float)[:, h - 1]
        out.append(fs.sample_dist(samp))
    return out


# ---- PyMC-forecast: a Bayesian challenger, through the canonical protocol -----
# The original study (pymc_forecast_sandwich_study.py) wrote its own schema to
# its own CSV and never entered the canonical store, so its numbers were not
# comparable with the arms here. This adapter reuses that study's model and fit
# unchanged and converts only the OUTPUT to a canonical Dist, via the same
# sample_dist every sampling arm uses.
PYMC_REFIT = int(os.environ.get("PYMC_REFIT", 10))   # ADVI fits are ~90s each
PYMC_TRAIN = int(os.environ.get("PYMC_TRAIN", 248))  # trailing lag-rows per fit


def pymc_dists(ch, h=1):
    """TEST per-step predictives from a Student-t regression on lagged changes.

    One ADVI fit costs roughly ninety seconds, so refitting at every test step
    would be over an hour per series. The cadence is PYMC_REFIT steps, stated
    here rather than hidden: parameters are up to that many steps stale, the
    lag covariates are always current, which is the same arrangement the
    statsforecast arms run under.
    """
    try:
        import numpy as _np
        import pymc_forecast_sandwich_study as _st
        from tabfm_wide_study import lag_rows as _lag_rows
    except Exception:                                  # noqa: BLE001
        return None
    ch = _np.asarray(ch, float)
    n = len(ch)
    lo = n - fs.TEST
    if lo - h - _st.LAGS - PYMC_TRAIN < 0:
        return None
    out, params = [], None
    for k, j in enumerate(range(lo, n)):
        if k % PYMC_REFIT == 0:
            tr_lo = j - PYMC_TRAIN
            Xtr, ytr = _lag_rows(ch, tr_lo, j, _st.LAGS, h)
            try:
                params = _st._fit_zreg(ytr, Xtr, seed=abs(hash((int(j), n))) % 10**6)
            except Exception:                          # noqa: BLE001
                return None
        a, b, sg, nu = params
        x = ch[j - h - _st.LAGS + 1:j - h + 1]
        mu = a + b @ x
        # posterior predictive draws: one Student-t draw per posterior draw
        g = _np.random.default_rng(int(j))
        samp = mu + sg * g.standard_t(_np.clip(nu, 2.1, 200.0))
        out.append(fs.sample_dist(samp))
    return out


# ---- Forecastability decomposition (issue #250): pooled-law arms ---------------
# Three state-blind predictives scored beside laplace on the same test steps, so
# the forecastability profile and its conformal share are paired differences of
# stored per-step log scores (summarize_canonical's dLL vs laplace):
#   F_hat = L_lap - L_unc,  X_cps = L_cps - L_unc,  left = L_lap - L_cps.
# Each reuses bench_core.conformal_dist, the conformal shape the foils already
# use. cps/cpsz share laplace(h)'s h-step mean, so they differ from laplace only
# in shape. cpsz standardizes by a separate simple scale model (EWMA of squared
# h-step residuals, as conformal_infogap._streams), NOT laplace's sd, which would
# import conditional-shape machinery into a pooled arm. A pool holds only what is
# resolved at the issue time j-h. "(W)" names cap the pool at the most recent W
# values; the bare name is expanding. Report all.
FC_MIN = 50                                     # smallest pool a law is quoted from
FC_ALPHA = 0.03                                 # scale EWMA rate
FC_FLOOR = 0.0025                               # scale^2 floor, x expanding mean square


_ISSUED = [None, None]                          # (key, issued): cps/cpsz share one pass


def _lap_issued(ch, h):
    """issued[j] = laplace's h-step Dist for target j, made after consuming ch[j-h].
    Same stepping as laplace_dists."""
    key = (h, len(ch), tuple(float(x) for x in ch))
    if _ISSUED[0] == key:
        return _ISSUED[1]
    f = laplace(h); st = None; issued = [None] * len(ch)
    for i, yv in enumerate(ch):
        d, st = f(yv, st)
        if i + h < len(ch):
            issued[i + h] = d[h - 1]
    _ISSUED[0], _ISSUED[1] = key, issued
    return issued


def _pooled_dists(ch, h, kind, win=0):
    import bench_core as bc
    ch = np.asarray(ch, float)
    n = len(ch)
    lo = n - TEST
    if kind != "unc":
        issued = _lap_issued(ch, h)
        r = [None] * n; z = [None] * n; sc = [0.0] * n
        v = None; g = 0.0; nr = 0
        for s in range(n):
            u = s - h                           # residual u resolves at origin s-h
            if u >= 0 and r[u] is not None:
                nr += 1
                g += (r[u] * r[u] - g) / nr
                v = r[u] * r[u] if v is None else (1 - FC_ALPHA) * v + FC_ALPHA * r[u] * r[u]
            if issued[s] is not None:
                r[s] = ch[s] - issued[s].mean
                sc[s] = math.sqrt(max(v, FC_FLOOR * g)) if v is not None else 0.0
                if sc[s] > 0 and math.isfinite(sc[s]):
                    z[s] = r[s] / sc[s]
    out = []
    for j in range(lo, n):
        cut = j - h + 1                         # targets < cut have resolved at issue
        if kind == "unc":
            pool = ch[:cut]
            point, scale = 0.0, 1.0
        elif kind == "cps":
            pool = np.array([x for x in r[:cut] if x is not None])
            point, scale = issued[j].mean, 1.0
        else:
            if not sc[j] > 0:
                return None
            pool = np.array([x for x in z[:cut] if x is not None])
            point, scale = issued[j].mean, sc[j]
        if win:
            pool = pool[-win:]
        if len(pool) < FC_MIN:
            return None
        out.append(bc.conformal_dist(point, pool, scale=scale))
    return out


# Matched pre/post conformalization pair (#250 review): cps differs from laplace
# in shape AND construction, so it cannot isolate the conformal step. lap_grid is
# laplace's h-step predictive read off a fixed quantile grid (identity rank map);
# lap_conf is the same grid after the state-blind rank map, the pooled empirical
# law of laplace's past PITs. Same Dist, same grid: they differ only in the map.
FC_LEVELS = [0.005, 0.01] + [round(0.02 + 0.024 * i, 3) for i in range(41)] + [0.99, 0.995]


def _lap_rank_dists(ch, h, conformal, win=0):
    ch = np.asarray(ch, float)
    n = len(ch)
    lo = n - TEST
    issued = _lap_issued(ch, h)
    u = [None] * n
    for s in range(n):
        if issued[s] is not None:
            u[s] = min(max(issued[s].cdf(float(ch[s])), 1e-6), 1 - 1e-6)
    out = []
    for j in range(lo, n):
        d = issued[j]
        if d is None:
            return None
        if conformal:
            pool = np.array([x for x in u[:j - h + 1] if x is not None])
            if win:
                pool = pool[-win:]
            if len(pool) < FC_MIN:
                return None
            ps = np.clip(np.quantile(pool, FC_LEVELS), 1e-6, 1 - 1e-6)
        else:
            ps = FC_LEVELS
        qs = np.maximum.accumulate([d.quantile(float(p)) for p in ps])
        out.append(fs.quantile_dist(FC_LEVELS, list(qs)))
    return out


# ---- laplace@PyMC: the frontier's "PyMC-laplace sandwich", through the canonical protocol
# laplace is the base; a Student-t regression on laplace's own normal scores
# z_t = Phi^{-1}(F_lap(y_t)) (the parade z) forecasts z, and the posterior
# mixture predictive in z is inverted through laplace's predictive, level by
# level. The July frontier scored this construction with a single frozen
# pre-test ADVI fit and reported only a mean LL; here it emits a Dist per step
# and refits on the PyMC arm's cadence (PYMC_REFIT steps, PYMC_TRAIN rows).
def lap_pymc_sandwich(ch, h=1):
    try:
        import numpy as _np
        from scipy import stats as _stats
        import pymc_forecast_sandwich_study as _st
        from tabfm_wide_study import lag_rows as _lag_rows
    except Exception:                                  # noqa: BLE001
        return None
    ch = _np.asarray(ch, float)
    n = len(ch)
    lo = n - TEST
    if lo - PYMC_TRAIN - h - _st.LAGS + 1 < h:
        return None
    # laplace's h-step predictive for every position, so z exists over the whole history
    f = laplace(h); st = None; queue = []; lap = [None] * n
    for i, yv in enumerate(ch):
        if len(queue) >= h:
            lap[i] = queue[-h][h - 1]
        d, st = f(yv, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    z = _np.zeros(n)
    for i in range(h, n):
        z[i] = _nppf(min(max(lap[i].cdf(ch[i]), 1e-6), 1 - 1e-6))
    out, params = [], None
    for k, j in enumerate(range(lo, n)):
        if k % PYMC_REFIT == 0:
            Xtr, ytr = _lag_rows(z, j - PYMC_TRAIN, j, _st.LAGS, h)
            try:
                params = _st._fit_zreg(ytr, Xtr, seed=abs(hash((int(j), n, "lap@pymc"))) % 10**6)
            except Exception:                          # noqa: BLE001
                return None
        a, b, sg, nu = params
        x = z[j - h - _st.LAGS + 1:j - h + 1]
        mu = a + b @ x                                   # one location per posterior draw
        nu = _np.clip(nu, 2.1, 200.0)
        # mixture-of-t CDF on a grid in z, inverted by interpolation at the standard levels
        glo = float(_np.min(mu - 25.0 * sg)); ghi = float(_np.max(mu + 25.0 * sg))
        grid = _np.linspace(glo, ghi, 801)
        cdf = _stats.t.cdf(grid[:, None], df=nu[None, :], loc=mu[None, :], scale=sg[None, :]).mean(axis=1)
        cdf = _np.maximum.accumulate(cdf)
        zq = _np.interp(_PITLEVELS, cdf, grid)
        G = lap[j]
        yq = [G.quantile(min(max(_ncdf(float(v)), 1e-6), 1 - 1e-6)) for v in zq]
        out.append(fs.quantile_dist(_PITLEVELS, list(_np.maximum.accumulate(yq))))
    return out


# ---- the learned model (#297): laplace at worst, from a trained checkpoint ------
# LEARNED_CKPT names the checkpoint written by learned_train.py. "learned" is
# the guaranteed mixture (frozen laplace + trained expert under the
# Aggregating Algorithm); "learned-expert" is the trained expert alone, so the
# two rows show what the training bought and what the wrapper costs. The arm
# emits the torch distributions' exact densities (no reconstruction).
LEARNED_CKPT = os.environ.get("LEARNED_CKPT", "")
LEARNED_TAG = os.environ.get("LEARNED_TAG", "")      # names the run: learned(<tag>), learned-expert(<tag>)
_learned_models = {}


class _FloatDist:
    """A torch distribution read as floats, for the canonical writer."""

    def __init__(self, d):
        self._d = d

    def logpdf(self, x):
        return float(self._d.logpdf(x))

    def cdf(self, x):
        return float(self._d.cdf(x))

    def crps(self, x):
        return float(self._d.crps(x))

    def quantile(self, p):
        return float(self._d.quantile(p))

    @property
    def mean(self):
        return float(self._d.mean)

    @property
    def std(self):
        return float(self._d.std)


def _learned_model(h):
    key = (LEARNED_CKPT, h)
    if key not in _learned_models:
        import torch
        from skaters.torch.learned import LearnedLaplace
        if not LEARNED_CKPT or not os.path.exists(LEARNED_CKPT):
            raise SystemExit(f"LEARNED_CKPT must name a checkpoint from learned_train.py (got {LEARNED_CKPT!r})")
        ck = torch.load(LEARNED_CKPT, map_location="cpu", weights_only=False)
        if int(ck["k"]) != int(h):
            raise SystemExit(f"checkpoint was trained at k={ck['k']}, arm runs at h={h}")
        m = LearnedLaplace(k=h, pi_lap=float(ck.get("pi_lap", 0.5)))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        _learned_models[key] = m
    return _learned_models[key]


def learned_dists(ch, h=1, which="mixture"):
    """TEST per-step predictives of the learned model: the mixture, or the
    trained expert alone. Same window convention as laplace_dists."""
    import torch
    m = _learned_model(h)
    ch = [float(v) for v in ch]
    start = len(ch) - TEST
    st = None; queue = []; out = []
    with torch.no_grad():
        for i, yv in enumerate(ch):
            if len(queue) >= h and i >= start:
                out.append(_FloatDist(queue[-h][h - 1]))
            d, st = m(yv, st)
            if which == "expert":
                _lap, lrn = st["pend"][-1]
                d = lrn
            queue.append(d)
            if len(queue) > h:
                queue.pop(0)
    return out


# ---- classical baselines, refit at EVERY step (#site: online classical) ------
# The published suites fit their classical baselines once at the window origin;
# our older studies refit every 25 steps and froze the variance in between.
# These canonical arms refit on the trailing history before every forecast, so
# each predictive uses everything observed so far: the classical rows are as
# online as laplace. Seasonal period by corpus (ARM_CORPUS): monthly 12, hourly
# 24, otherwise none (AutoETS cannot carry 52; weekly is non-seasonal here).
CLASSICAL_FIT_WIN = int(os.environ.get("CLASSICAL_FIT_WIN", 750))


def _season():
    c = os.environ.get("ARM_CORPUS", "")
    return {"monthly": 12, "m4-hourly": 24}.get(c, 1)


def statsforecast_dists(ch, h=1, model="AutoARIMA", nsteps=None):
    """TEST per-step Gaussian predictives from a statsforecast model refit every
    step (rolling CV, refit=1), the 90% band read as the Gaussian scale.
    AutoARIMA's order search at every step costs minutes per series, so its
    order (p,d,q)(P,D,Q) is chosen once by AutoARIMA on the pre-test history and
    the coefficients are re-estimated at every step."""
    import pandas as pd
    import warnings
    from statsforecast import StatsForecast
    from statsforecast.models import ARIMA, AutoARIMA, AutoETS, AutoTheta
    import bench_core as bc
    ns = nsteps or TEST                    # nsteps > TEST: calibration steps first (conformal_arms)
    y = np.asarray(ch, float)[-(CLASSICAL_FIT_WIN + ns + h):]
    n = len(y)
    m = _season()
    def _arima():
        pre = y[:n - ns]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = AutoARIMA(season_length=m).fit(pre)
        p_, q_, P_, Q_, mm, d_, D_ = a.model_["arma"][:7]
        coef = a.model_.get("coef", {})
        return ARIMA(order=(p_, d_, q_), season_length=max(int(mm), 1), seasonal_order=(P_, D_, Q_),
                     include_mean="intercept" in coef, include_drift="drift" in coef, alias="AutoARIMA")
    mk = {"AutoARIMA": _arima,
          "AutoETS": lambda: AutoETS(season_length=min(m, 24)),
          "AutoTheta": lambda: AutoTheta(season_length=m)}[model]
    df = pd.DataFrame({"unique_id": "s", "ds": pd.date_range("2000-01-01", periods=n, freq="D"), "y": y})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf = StatsForecast(models=[mk()], freq="D", n_jobs=1)
            cv = sf.cross_validation(df=df, h=h, step_size=1, n_windows=ns, level=[90],
                                     refit=1).sort_values(["cutoff", "ds"])
    except Exception:                                   # noqa: BLE001
        return None
    name = cv.columns[[c for c in range(len(cv.columns)) if cv.columns[c] not in
                       ("unique_id", "ds", "cutoff", "y")][0]]
    out = []
    for cutoff, g in cv.groupby("cutoff", sort=True):
        r = g.iloc[h - 1]
        mu, lo, hi = float(r[name]), float(r[f"{name}-lo-90"]), float(r[f"{name}-hi-90"])
        if not (math.isfinite(mu) and math.isfinite(lo) and math.isfinite(hi)):
            return None                                  # the fit failed on this series: not scored
        out.append(bc.gauss_dist(mu, lo, hi))
    return out if len(out) == ns else None


# smooth (Svetunkov, Theodosiou, Tsaprounis; PyPI smooth 1.2.0, LGPL-2.1), issue #411.
# Single-source-of-error state-space models with automatic selection by AICc.
# Each fit takes 0.01-0.2 s, so selection AND estimation are redone at every test
# step (fully refit, no frozen order). TBATS is left out: smooth 1.2.0 returned a
# degenerate forecast (mean 0, lower bound 0) on a plain random-walk series.
SMOOTH_MODELS = ("AutoADAM", "ES", "AutoCES", "AutoMSARIMA")


def smooth_dists(ch, h=1, model="AutoADAM", nsteps=None):
    """TEST per-step predictives from a ``smooth`` model refit every step on the
    trailing ``CLASSICAL_FIT_WIN`` history, the same windows and targets as
    ``statsforecast_dists``. smooth's analytic ("approximate") 90% interval is read
    as a Gaussian scale, as for the statsforecast arms; with additive errors (the
    change series are signed, so selection lands on additive models) the h=1
    predictive is Gaussian and the band is exact."""
    import warnings
    import smooth
    import bench_core as bc
    ns = nsteps or TEST
    y = np.asarray(ch, float)[-(CLASSICAL_FIT_WIN + ns + h):]
    n = len(y)
    m = _season()
    lags = [1] if m == 1 else [1, m]
    mk = {"AutoADAM": lambda: smooth.AutoADAM(model="ZXZ", lags=lags),
          "ES": lambda: smooth.ES(model="ZXZ", lags=lags),
          "AutoCES": lambda: smooth.AutoCES(lags=lags),
          "AutoMSARIMA": lambda: smooth.AutoMSARIMA(lags=lags)}[model]
    out = []
    for j in range(ns):
        train = y[:n - h - ns + 1 + j]                   # forecast origin h steps before y[n - ns + j]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fm = mk()
                fitted = fm.fit(train)
                fitted = fitted if hasattr(fitted, "predict") else fm
                p = fitted.predict(h=h, interval="approximate", level=[0.9])
            mu = float(p.mean.iloc[h - 1])
            lo, hi = float(p.lower.iloc[h - 1, 0]), float(p.upper.iloc[h - 1, 0])
        except Exception:                               # noqa: BLE001
            return None
        if not (math.isfinite(mu) and math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            return None                                  # the fit failed on this series: not scored
        out.append(bc.gauss_dist(mu, lo, hi))
    return out


def garch_t_dists(ch, h=1):
    """TEST per-step GARCH(1,1)-t predictives on the changes, refit every step
    on the trailing window (one-step only)."""
    if h != 1:
        return None
    import warnings
    from arch import arch_model
    import bench_core as bc
    y = np.asarray(ch, float); n = len(y)
    start = n - TEST
    sc = 1.0 / (np.std(y[:start]) or 1.0); ys = y * sc
    out = []
    for t in range(start, n):
        hist = ys[max(0, t - CLASSICAL_FIT_WIN):t]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = arch_model(hist, mean="Constant", vol="GARCH", p=1, q=1, dist="t",
                               rescale=False).fit(disp="off", options={"maxiter": 200})
            f = r.forecast(horizon=1, reindex=False)
            mu = float(f.mean.values[-1, 0]); var = float(f.variance.values[-1, 0])
            nu = float(r.params["nu"])
        except Exception:                               # noqa: BLE001
            return None
        if not (math.isfinite(mu) and math.isfinite(var) and var > 0 and math.isfinite(nu)):
            return None                                  # the fit failed on this series: not scored
        out.append(bc.student_t_dist(mu, var, nu).scale(1.0 / sc))
    return out


# ---- laplace with extra seasonal periods in its pool (weekly annual cycle) ----
# laplace's pool carries seasonal candidates at periods 7, 12 and 24 only. On
# weekly series the foundation models' edge sits on series with a lag-52 annual
# cycle (+0.14..+0.19 nats on the seasonal tag). This arm is laplace with the
# same three seasonal families added at extra periods (seasonal difference,
# hedged seasonal anchor, and seasonal difference + EMA), everything else
# identical. laplace's defaults are untouched.
def laplace_extra_periods(k=1, periods=(52,), tails="gpd", fourier=(), shash_grid=(), octave=False, extra=None, leaf=None):
    from functools import partial
    from skaters import api as _api
    from skaters.conjugate import conjugate as _conj
    from skaters.leaf import leaf as _leaf
    from skaters.transform import ema_transform, seasonal_anchor, seasonal_difference
    from skaters.terminal import terminal_leaf_ensemble

    def single(kk):
        cands, depths, _ = _api._build_candidates(kk)
        if octave:                         # reliability-gated two-speed scale (#320)
            from octave import octave_standardize
            cands.append(_conj(_leaf(k=kk), octave_standardize(), k=kk)); depths.append(1)
            for a in (0.05, 0.1):
                cands.append(_conj(_conj(_leaf(k=kk), ema_transform(a), k=kk), octave_standardize(), k=kk))
                depths.append(2)
        for e_, d_ in shash_grid:          # sinh-arcsinh: tail weight and skew (#320)
            from shash import shash as _shash
            cands.append(_conj(_leaf(k=kk), _shash(e_, d_), k=kk)); depths.append(1)
            cands.append(_conj(_conj(_leaf(k=kk), ema_transform(0.1), k=kk), _shash(e_, d_), k=kk)); depths.append(2)
        for P_ in fourier:                 # non-integer period: online Fourier harmonics
            from fourier_seasonal import fourier_seasonal
            cands.append(_conj(_leaf(k=kk), fourier_seasonal(P_), k=kk)); depths.append(1)
            for a in (0.05, 0.1):
                cands.append(_conj(_conj(_leaf(k=kk), ema_transform(a), k=kk), fourier_seasonal(P_), k=kk))
                depths.append(2)
        for p in periods:
            cands.append(_conj(_leaf(k=kk), seasonal_difference(p), k=kk)); depths.append(1)
            cands.append(_conj(_leaf(k=kk), seasonal_anchor(p), k=kk)); depths.append(1)
            for a in (0.05, 0.1):
                cands.append(_conj(_conj(_leaf(k=kk), ema_transform(a), k=kk), seasonal_difference(p), k=kk))
                depths.append(2)
        for chain, depth in (extra(kk) if extra else ()):   # untested transforms: POOL_EXTRAS
            cands.append(chain); depths.append(depth)
        f = terminal_leaf_ensemble(cands, k=kk, leaf_fn=leaf or _api._objective_leaf("crps", 0.03),
                                   learning_rate=0.8, complexity_penalty=0.005, depths=depths,
                                   max_components=20, forget=0.99)
        return _api._project(f, k=kk)

    f = _api.multiscale(single, k=k, scales=None)
    if tails == "gpd":
        f = _api._gpdtails(f, k=k)
    return _api._parade(f, k=k)


def laplace_extra_periods_dists(ch, h=1, periods=(52,), fourier=(), shash_grid=(), octave=False, extra=None, leaf=None):
    f = laplace_extra_periods(h, periods, fourier=fourier, shash_grid=shash_grid, octave=octave, extra=extra, leaf=leaf); st = None; queue = []; out = []
    start = len(ch) - TEST
    for i, yv in enumerate(ch):
        if len(queue) >= h and i >= start:
            out.append(queue[-h][h - 1])
        d, st = f(yv, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    return out



# ---- seasonal heteroskedasticity (CSP on M4 hourly, 2026-11-16) ----
# CSP's edge on M4 hourly sits on series whose change-volatility varies with
# the hour of day (phase-scale ratio > 3: +0.127 nats, 76% of 312 series;
# flat ratio: laplace wins 93%). laplace's leaf keeps one phase-averaged
# scale. seasonal_scale(period) conditions the scale on the phase; measured
# two ways, everything else identical to laplace:
#   laplace(ss24): the transform OUTSIDE laplace, conjugate(laplace, ss24):
#                  the user says the period, no pool change, granger untouched
#   laplace(+ss24): ss24 as pool candidates (over seasonal_difference(24) and
#                  over seasonal_anchor(24)), via the extra= hook
def _ss_extras(kk, period):
    from skaters.conjugate import conjugate as C
    from skaters.leaf import leaf as L
    from skaters.transform import seasonal_anchor, seasonal_difference, seasonal_scale
    def c(*ts):                       # leaf <- ts[0] <- ts[1] ...: innermost first
        f = L(k=kk)
        for t in ts:
            f = C(f, t, k=kk)
        return f
    return [(c(seasonal_difference(period), seasonal_scale(period, center=False)), 2),
            (c(seasonal_anchor(period), seasonal_scale(period, center=False)), 2)]


def laplace_seasonal_scale_dists(ch, h=1, period=24, inside=False, center=False):
    if inside:
        return laplace_extra_periods_dists(ch, h, (), extra=lambda kk: _ss_extras(kk, period))
    from skaters.conjugate import conjugate
    from skaters.transform import seasonal_scale
    f = conjugate(laplace(h), seasonal_scale(period, center=center), k=h); st = None; queue = []; out = []
    start = len(ch) - TEST
    for i, yv in enumerate(ch):
        if len(queue) >= h and i >= start:
            out.append(queue[-h][h - 1])
        d, st = f(yv, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    return out


# ---- HAR scale transform, QLIKE vs squared-error fit (issue #414) ----
# Corsi's heterogeneous autoregression on the squared deviations, learned
# online (pool_transforms.har). The two losses differ only in the fitting
# objective: the coherence question of Puke and Schweikert (SSRN 5233349).
#   HAR-qlike / HAR-mse:            the transform alone, a Gaussian predictive
#   laplace(har) / laplace(har-mse): laplace forecasting the HAR-standardised series
# Windows follow the corpus frequency (Corsi's 1/5/22 is for daily data). h=1.
HAR_WINDOWS = {"daily": (1, 5, 22), "weekly": (1, 4, 13), "monthly": (1, 3, 12),
               "m4-hourly": (1, 24, 168)}


def har_dists(ch, h=1, loss="qlike", inner="unit"):
    if h != 1:
        return None
    from skaters.conjugate import conjugate
    import pool_transforms as pt
    win = HAR_WINDOWS.get(os.environ.get("ARM_CORPUS", ""), (1, 5, 22))
    if inner == "unit":
        def base(y, st):                                  # fixed N(0, 1): the transform's own predictive
            return [Dist.gaussian(0.0, 1.0)], st
    else:
        base = laplace(1)
    f = conjugate(base, pt.har(windows=win, loss=loss), k=1); st = None; prev = None; out = []
    start = len(ch) - TEST
    for i, yv in enumerate(ch):
        if prev is not None and i >= start:
            out.append(prev)
        d, st = f(yv, st)
        prev = d[0]
    return out


# ---- phase dispersion (the repeating-dispersion question, 2026-11-16) ----
# From the preds: CSP's hourly edge is dispersion, not location (its median is
# less accurate on 69% of series), and laplace's z^2 rises with the hour-of-day
# variance (slope 0.63; 0.70 on strongly patterned series) where CSP's rises
# 0.26. This wrapper learns a multiplicative factor on laplace's issued scale
# per phase of a candidate period, from laplace's own parade z, shrunk toward 1
# by visit count, and picks the period (or none) by cumulative Gaussian
# log-likelihood gain. Nothing upstream of the predictive changes. k=1.
def phase_dispersion(base, periods=(7, 12, 24), alpha=0.05, prior=3.0):
    """see laplace(pd); alpha is the per-phase EWMA rate of z^2, prior the shrink count"""
    def f(y, state):
        if state is None:
            state = {"base": None, "t": 0,
                     "raw": {m: [1.0] * m for m in periods}, "n": {m: [0] * m for m in periods},
                     "gain": {m: 0.0 for m in periods}, "used": {m: 1.0 for m in periods}}
        dists, bst = base(y, state["base"])
        state["base"] = bst
        t = state["t"]
        z = bst["z"][0] if isinstance(bst, dict) and bst.get("z") else None
        if z is not None and math.isfinite(z):
            z2 = z * z
            for m in periods:
                p = t % m
                v = state["used"][m]                       # the factor this tick's forecast would have used
                state["gain"][m] += -0.5 * math.log(v) - z2 / (2.0 * v) + z2 / 2.0
                state["n"][m][p] += 1
                state["raw"][m][p] += alpha * (z2 - state["raw"][m][p])
        # factor for the NEXT tick, per period, shrunk toward 1 by visits
        for m in periods:
            p = (t + 1) % m
            n = state["n"][m][p]
            state["used"][m] = (n * state["raw"][m][p] + prior * 1.0) / (n + prior)
        best = max(periods, key=lambda m: state["gain"][m])
        fac = state["used"][best] if state["gain"][best] > 0.0 else 1.0
        state["t"] = t + 1
        if fac == 1.0:
            return dists, state
        a = math.sqrt(fac)
        out = []
        for d in dists:
            med = d.quantile(0.5)
            out.append(d.affine(a, med * (1.0 - a)))
        return out, state
    return f


def laplace_phase_dispersion_dists(ch, h=1, periods=(7, 12, 24), alpha=0.05, prior=3.0):
    f = phase_dispersion(laplace(h), periods=periods, alpha=alpha, prior=prior); st = None; queue = []; out = []
    start = len(ch) - TEST
    for i, yv in enumerate(ch):
        if len(queue) >= h and i >= start:
            out.append(queue[-h][h - 1])
        d, st = f(yv, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    return out


# ---- same-phase pool candidate (the attraction-points question, 2026-11-16) ----
# Per test point, CSP's gain over laplace is +0.50 nats when the outcome lands
# within 0.1 laplace-std of a value seen at the same phase in the last eight
# cycles (half of all hourly test points) and negative when it does not: the
# series returns to where it has been at that hour, and CSP's pool has mass
# there. This candidate is that pool as a skater: a mixture with one Gaussian
# on each of the last M same-phase values, recency-weighted, bandwidth from an
# EWMA of the nearest-neighbour residual, so it can enter laplace's pool and be
# weighted by likelihood like every other candidate. k=1; level coordinates.
def seasonal_pool_skater(period, m=8, lam=0.8, alpha=0.05, k=1):
    assert k == 1
    def f(y, state):
        if state is None:
            state = {"buf": [], "h": None}
        buf = state["buf"]
        # score the incoming y against the pool to update the bandwidth
        past = [buf[-period * j] for j in range(1, m + 1) if len(buf) >= period * j]
        if past and math.isfinite(y):
            r = min(abs(y - v) for v in past)
            state["h"] = r if state["h"] is None else state["h"] + alpha * (r - state["h"])
        buf.append(y if math.isfinite(y) else (buf[-1] if buf else 0.0))
        if len(buf) > period * m + 1:
            del buf[0]
        # predictive for the next tick: same phase as t+1 = positions -period+1, -2*period+1, ...
        comps = []
        for j in range(1, m + 1):
            idx = len(buf) - period * j
            if idx < 0:
                break
            comps.append((lam ** (j - 1), buf[idx]))
        if not comps:
            return [Dist([(1.0, buf[-1], 1.0)])], state
        spread = max(st_dev_floor(state["h"], buf), 1e-9)
        tot = sum(w for w, _ in comps)
        return [Dist([(w / tot, mu, spread) for w, mu in comps])], state
    return f


def st_dev_floor(h, buf):
    """bandwidth: the nearest-neighbour EWMA, floored by a small fraction of the
    recent range so a long run of exact repeats cannot collapse the mixture."""
    recent = buf[-64:]
    rng = (max(recent) - min(recent)) if len(recent) > 1 else 0.0
    base = h if h is not None else (rng / 4.0 if rng > 0 else 1.0)
    return max(base, 0.02 * rng, 1e-9)


def _spool_extras(kk, periods):
    return [(seasonal_pool_skater(p, k=kk), 1) for p in periods]


def laplace_spool_dists(ch, h=1, periods=(24,)):
    return laplace_extra_periods_dists(ch, h, (), extra=lambda kk: _spool_extras(kk, periods))


# ---- phase-pool TERMINAL LEAF (the attraction-points question, take two) ----
# The trunk combines candidate MEANS and the terminal leaf models the residual
# (terminal.py: pred = leaf_pred.shift(mu)), so a multimodal candidate in the
# pool contributes only its mean: laplace(+spool) was a wash (64/328/22). The
# shape has to come from the leaf. This leaf keeps the default CRPS leaf and
# adds, per candidate period, a mixture with one Gaussian on each of the last
# M same-phase RESIDUALS (recency weights, bandwidth c * running sigma), and
# mixes the lot by the Aggregating Algorithm on realised log score with a
# prior on the CRPS leaf, so it is never far behind the default leaf and the
# pool only takes weight where the residual returns to where it has been at
# that phase.
def phase_pool_leaf(k=1, periods=(24,), m=8, lam=0.8, c=0.5, scale_alpha=0.03,
                    forget=0.99, eta=1.0, prior=2.0):
    from skaters.leaf import crps_leaf
    base = crps_leaf(k=k, scale_alpha=scale_alpha)
    n_arms = 1 + len(periods)
    def _leaf(r, state):
        if state is None:
            state = {"base": None, "buf": [], "lw": [prior] + [0.0] * len(periods), "pending": None}
        if state["pending"] is not None and math.isfinite(r):
            for i, d in enumerate(state["pending"]):
                lp = d.logpdf(r)
                lp = 20.0 if lp > 20.0 else (-20.0 if not (lp >= -20.0) else lp)
                state["lw"][i] = forget * state["lw"][i] + eta * lp
        bd, state["base"] = base(r, state["base"])
        base_pred = bd[0]
        v = state["base"].get("v", 0.0)
        sig = math.sqrt(v) if (math.isfinite(v) and v > 0) else (abs(r) if math.isfinite(r) and r != 0 else 1e-6)
        buf = state["buf"]
        buf.append(r if math.isfinite(r) else 0.0)
        if len(buf) > max(periods) * m + 1:
            del buf[0]
        preds = [base_pred]
        for P in periods:
            comps = []
            for j in range(1, m + 1):
                idx = len(buf) - P * j                    # residual at the phase of the NEXT tick: tick t+1-P*j
                if idx < 0 or idx >= len(buf):
                    continue
                comps.append((lam ** (j - 1), buf[idx]))
            if not comps:
                preds.append(base_pred); continue
            tot = sum(w for w, _ in comps)
            preds.append(Dist([(w / tot, mu, max(c * sig, 1e-9)) for w, mu in comps]))
        state["pending"] = preds
        mx = max(state["lw"]); w = [math.exp(x - mx) for x in state["lw"]]; tw = sum(w)
        out = Dist.combine(preds, [x / tw for x in w])
        if len(out) > 20:
            out = out.prune(20)
        return [out], state
    return _leaf


def laplace_leaf_dists(ch, h=1, leaf=None):
    f = laplace(h, leaf=leaf); st = None; queue = []; out = []
    start = len(ch) - TEST
    for i, yv in enumerate(ch):
        if len(queue) >= h and i >= start:
            out.append(queue[-h][h - 1])
        d, st = f(yv, st)
        queue.append(d)
        if len(queue) > h:
            queue.pop(0)
    return out


# ---- phase-SCALE terminal leaf (dispersion by phase, inside the leaf) ----
# The CRPS leaf with its running sigma multiplied by a per-phase factor f_p
# learned from the residuals' squared standardised errors at that phase (EWMA,
# shrunk toward 1 by visits), one factor track per candidate period, and the
# plain leaf kept alongside: the issued residual law is the Aggregating-
# Algorithm mixture of the plain and the phase-scaled predictives on realised
# log score with a prior on the plain leaf. The scale mixture's CRPS weights
# are shared (one base leaf), only the scale changes, so where phases look
# alike the factors sit at 1 and the leaf is the default leaf.
def phase_scale_leaf(k=1, periods=(24,), alpha=0.1, prior_n=3.0, forget=0.99, eta=1.0, prior=2.0):
    from skaters.leaf import crps_leaf
    base = crps_leaf(k=k, scale_alpha=0.03)
    def _leaf(r, state):
        if state is None:
            state = {"base": None, "t": 0, "raw": {P: [1.0] * P for P in periods}, "n": {P: [0] * P for P in periods},
                     "lw": [prior] + [0.0] * len(periods), "pending": None, "used": {P: 1.0 for P in periods}}
        t = state["t"]
        if state["pending"] is not None and math.isfinite(r):
            for i, d in enumerate(state["pending"]):
                lp = d.logpdf(r)
                lp = 20.0 if lp > 20.0 else (-20.0 if not (lp >= -20.0) else lp)
                state["lw"][i] = forget * state["lw"][i] + eta * lp
        bd, state["base"] = base(r, state["base"])
        base_pred = bd[0]
        v = state["base"].get("v", 0.0)
        if math.isfinite(r) and v > 0:
            z2 = r * r / v
            for P in periods:
                p = t % P
                state["n"][P][p] += 1
                state["raw"][P][p] += alpha * (z2 - state["raw"][P][p])
        preds = [base_pred]
        for P in periods:
            p = (t + 1) % P
            n = state["n"][P][p]
            f = (n * state["raw"][P][p] + prior_n * 1.0) / (n + prior_n)
            a = math.sqrt(max(f, 1e-6))
            preds.append(base_pred.affine(a, 0.0))
        state["pending"] = preds
        state["t"] = t + 1
        mx = max(state["lw"]); w = [math.exp(x - mx) for x in state["lw"]]; tw = sum(w)
        out = Dist.combine(preds, [x / tw for x in w])
        if len(out) > 20:
            out = out.prune(20)
        return [out], state
    return _leaf


# ---- periodic-variance terminal leaf (smooth phase factor, Fourier) ----
# Per-phase cells learn too slowly or too noisily (psleaf: wash; pd with a
# 20-cycle memory: +0.021; with a 5-cycle memory: wash). The factor should be a
# smooth periodic function: log f(phase) = sum_j a_j cos + b_j sin over J
# harmonics of each candidate period, coefficients learned online by gradient
# ascent on the Gaussian log score of the standardised residual, -0.5 log f -
# z^2 / (2 f), whose gradient in each coefficient is 0.5 (z^2 / f - 1) times
# the basis value. 2J numbers per period instead of P cells. Same AA gate
# against the plain leaf as phase_scale_leaf.
def phase_fourier_leaf(k=1, periods=(24,), J=3, lr=0.02, forget=0.99, eta=1.0, prior=2.0, cap=2.5,
                       pit_z=False, hard=False, tgate=0.0, dm_forget=None):
    dmf = forget if dm_forget is None else dm_forget
    """pit_z: standardise through the base predictive's own PIT (Phi^-1 of
    base_pred.cdf(r)), which is bounded and tail-robust, instead of r^2 / v;
    hard: pick plain or the best period by cumulative gain (as the wrapper
    laplace(pd) does) instead of the AA mixture."""
    from skaters.leaf import crps_leaf
    from skaters.tails import _phi_inv as _pinv
    base = crps_leaf(k=k, scale_alpha=0.03)
    def basis(P, t):
        ang = 2.0 * math.pi * (t % P) / P
        return [math.cos(j * ang) for j in range(1, J + 1)] + [math.sin(j * ang) for j in range(1, J + 1)]
    def logf(coef, b):
        v = sum(c * x for c, x in zip(coef, b))
        return max(-cap, min(cap, v))
    def _leaf(r, state):
        if state is None:
            state = {"base": None, "t": 0, "coef": {P: [0.0] * (2 * J) for P in periods},
                     "lw": [prior] + [0.0] * len(periods), "pending": None,
                     # tgate: discounted mean, mean square and count of the per-step score
                     # difference (scaled minus plain), one track per period
                     "dm": [0.0] * len(periods), "dv": [0.0] * len(periods), "dn": [0.0] * len(periods)}
        t = state["t"]
        if state["pending"] is not None and math.isfinite(r):
            lps = []
            for i, d in enumerate(state["pending"]):
                lp = d.logpdf(r)
                lp = 20.0 if lp > 20.0 else (-20.0 if not (lp >= -20.0) else lp)
                state["lw"][i] = forget * state["lw"][i] + eta * lp
                lps.append(lp)
            for i in range(len(periods)):
                dlt = lps[i + 1] - lps[0]
                state["dm"][i] = dmf * state["dm"][i] + (1 - dmf) * dlt
                state["dv"][i] = dmf * state["dv"][i] + (1 - dmf) * dlt * dlt
                state["dn"][i] = dmf * state["dn"][i] + 1.0
        bd, state["base"] = base(r, state["base"])
        base_pred = bd[0]
        v = state["base"].get("v", 0.0)
        if math.isfinite(r) and v > 0:
            if pit_z and state.get("prev_base") is not None:
                u = min(max(state["prev_base"].cdf(r), 1e-9), 1.0 - 1e-9)
                z2 = _pinv(u) ** 2
            else:
                z2 = r * r / v
            for P in periods:
                b = basis(P, t)                       # this tick's phase
                f = math.exp(logf(state["coef"][P], b))
                g = 0.5 * (min(z2 / f, 25.0) - 1.0)   # d/dlogf of the Gaussian log score, clipped
                state["coef"][P] = [c + lr * g * x for c, x in zip(state["coef"][P], b)]
        state["prev_base"] = base_pred
        preds = [base_pred]
        for P in periods:
            a = math.exp(0.5 * logf(state["coef"][P], basis(P, t + 1)))   # next tick's phase
            preds.append(base_pred.affine(a, 0.0))
        state["pending"] = preds
        state["t"] = t + 1
        if tgate > 0.0:
            # switch to a period's scaled predictive only when its discounted mean
            # gain over the plain leaf exceeds tgate standard errors
            best, best_t = 0, 0.0
            for i in range(len(periods)):
                n = state["dn"][i]
                if n < 30:
                    continue
                var = max(state["dv"][i] - state["dm"][i] ** 2, 1e-12)
                tstat = state["dm"][i] / math.sqrt(var / n)
                if tstat > tgate and tstat > best_t:
                    best, best_t = i + 1, tstat
            return [preds[best]], state
        if hard:
            best = max(range(len(preds)), key=lambda i: state["lw"][i])
            return [preds[best]], state
        mx = max(state["lw"]); w = [math.exp(x - mx) for x in state["lw"]]; tw = sum(w)
        out = Dist.combine(preds, [x / tw for x in w])
        if len(out) > 20:
            out = out.prune(20)
        return [out], state
    return _leaf

# ---- same-phase pool as the TERMINAL LEAF (2026-11-30) ----
# laplace(+spool24) put the same-phase pool in the trunk, where only its mean
# survives (+0.008 on hourly). Here it is the leaf's predictive: a mixture with
# one Gaussian on each of the last m same-phase RESIDUALS (the leaf sees the
# trunk's residual, not y, so the pool is the residual's conditional law by
# phase: location and shape as well as the scale that phase_fourier_leaf
# carries), recency weights lam^j, bandwidth an EWMA of the nearest-neighbour
# distance floored at bw_floor base sigmas, blended with eps of the plain leaf
# so a miss costs at most log(1/eps). Issued only when its discounted mean
# log-score gain over the plain leaf exceeds tgate standard errors (the gate
# that made pfz24t2m800 inert on FRED); otherwise the plain leaf, unchanged.
def gated_pool_leaf(k=1, period=24, m=8, lam=0.8, alpha=0.05, eps=0.2, bw_floor=0.05,
                    tgate=2.0, dm_forget=0.99875, control=False):
    """control=True adds a second key to the gate. A CONTROL pool is built the
    same way from residuals half a period out of phase. The same-phase pool is
    issued only if it beats the plain leaf AND the control pool, each by tgate
    standard errors. A sticky series (a policy rate: changes almost always 0)
    looks the same at every lag, so its control pool matches the same-phase
    pool and the gate stays shut; the gain has to be specific to the phase."""
    from skaters.leaf import crps_leaf
    base = crps_leaf(k=k, scale_alpha=0.03)
    off = period // 2
    span = period * m + off + 1

    def _track(st, key, dlt):
        st[key][0] = dm_forget * st[key][0] + (1 - dm_forget) * dlt
        st[key][1] = dm_forget * st[key][1] + (1 - dm_forget) * dlt * dlt
        st[key][2] = dm_forget * st[key][2] + 1.0

    def _t(st, key):
        mu, sq, n = st[key]
        if n < 30:
            return -1e18
        return mu / math.sqrt(max(sq - mu * mu, 1e-12) / n)

    def _nn(buf, r, shift):
        past = [buf[-(period * j + shift)] for j in range(1, m + 1) if len(buf) >= period * j + shift]
        return min(abs(r - v) for v in past) if past else None

    def _pool(buf, shift, h, sig, base_pred):
        comps = []
        for j in range(1, m + 1):
            idx = len(buf) - period * j - shift          # shift=0: same phase as the next tick
            if idx < 0:
                break
            comps.append((lam ** (j - 1), buf[idx]))
        if len(comps) < 3 or h is None or not sig > 0.0:
            return base_pred
        bw = max(h, bw_floor * sig, 1e-12)
        tot = sum(w for w, _ in comps)
        out = Dist.combine([Dist([(w / tot, mu, bw) for w, mu in comps]), base_pred], [1.0 - eps, eps])
        return out.prune(20) if len(out) > 20 else out

    def _leaf(r, state):
        if state is None:
            state = {"base": None, "buf": [], "h": None, "hc": None, "pending": None,
                     "g": [0.0, 0.0, 0.0], "gc": [0.0, 0.0, 0.0]}
        buf = state["buf"]
        if state["pending"] is not None and math.isfinite(r):
            lp = []
            for d in state["pending"]:
                x = d.logpdf(r)
                lp.append(20.0 if x > 20.0 else (-20.0 if not (x >= -20.0) else x))
            _track(state, "g", lp[1] - lp[0])            # same-phase pool over the plain leaf
            _track(state, "gc", lp[1] - lp[2])           # same-phase pool over the control pool
        if math.isfinite(r):
            for key, shift in (("h", 0), ("hc", off)):
                nn = _nn(buf, r, shift)
                if nn is not None:
                    state[key] = nn if state[key] is None else state[key] + alpha * (nn - state[key])
        buf.append(r if math.isfinite(r) else 0.0)
        if len(buf) > span:
            del buf[0]
        bd, state["base"] = base(r, state["base"])
        base_pred = bd[0]
        sig = math.sqrt(max(state["base"].get("v", 0.0), 0.0))
        alt = _pool(buf, 0, state["h"], sig, base_pred)
        ctrl = _pool(buf, off, state["hc"], sig, base_pred) if control else base_pred
        state["pending"] = [base_pred, alt, ctrl]
        if _t(state, "g") > tgate and (not control or _t(state, "gc") > tgate):
            return [alt], state
        return [base_pred], state
    return _leaf


# ---- analogue pool as the terminal leaf: neighbours by recent residual PATH ----
# gated_pool_leaf picks neighbours by clock phase. The 2026-11-17 occupancy
# work found that nearest-neighbour predictability of laplace's own residuals
# tracks where foundation models beat it (rho +0.43 with Chronos-2's gain on
# hourly), with no period involved. This leaf is that finding as a component:
# the pool sits on the residuals that FOLLOWED the K past windows whose last m
# residuals were closest to the current last m. Same bandwidth rule, blend and
# standard-error gate as gated_pool_leaf. Control key: a pool on the K most
# RECENT residuals, so the gain must come from the similarity matching (a
# sticky series' nearest windows and recent windows are the same zeros).
def analog_pool_leaf(k=1, m=3, K=8, window=600, alpha=0.05, eps=0.2, bw_floor=0.05,
                     tgate=2.0, dm_forget=0.99875, control=True):
    from skaters.leaf import crps_leaf
    base = crps_leaf(k=k, scale_alpha=0.03)

    def _track(st, key, dlt):
        st[key][0] = dm_forget * st[key][0] + (1 - dm_forget) * dlt
        st[key][1] = dm_forget * st[key][1] + (1 - dm_forget) * dlt * dlt
        st[key][2] = dm_forget * st[key][2] + 1.0

    def _t(st, key):
        mu, sq, n = st[key]
        if n < 30:
            return -1e18
        return mu / math.sqrt(max(sq - mu * mu, 1e-12) / n)

    def _neighbours(buf):
        n = len(buf)
        if n < m + K + 1:
            return None
        cur = buf[n - m:]
        cands = []
        for s in range(m, n):                        # buf[s-m:s] a past window, buf[s] what followed
            d = 0.0
            for j in range(m):
                e = buf[s - m + j] - cur[j]
                d += e * e
            cands.append((d, buf[s]))
        cands.sort(key=lambda t: t[0])
        return [v for _, v in cands[:K]]

    def _mix(centres, h, sig, base_pred):
        if not centres or h is None or not sig > 0.0:
            return base_pred
        bw = max(h, bw_floor * sig, 1e-12)
        w = 1.0 / len(centres)
        out = Dist.combine([Dist([(w, mu, bw) for mu in centres]), base_pred], [1.0 - eps, eps])
        return out.prune(20) if len(out) > 20 else out

    def _leaf(r, state):
        if state is None:
            state = {"base": None, "buf": [], "h": None, "hc": None, "pending": None,
                     "cen": None, "cenc": None, "g": [0.0, 0.0, 0.0], "gc": [0.0, 0.0, 0.0]}
        buf = state["buf"]
        if state["pending"] is not None and math.isfinite(r):
            lp = []
            for d in state["pending"]:
                x = d.logpdf(r)
                lp.append(20.0 if x > 20.0 else (-20.0 if not (x >= -20.0) else x))
            _track(state, "g", lp[1] - lp[0])            # analogue pool over the plain leaf
            _track(state, "gc", lp[1] - lp[2])           # analogue pool over the recent-residual pool
        if math.isfinite(r):
            for key, cen in (("h", state["cen"]), ("hc", state["cenc"])):
                if cen:
                    nn = min(abs(r - v) for v in cen)
                    state[key] = nn if state[key] is None else state[key] + alpha * (nn - state[key])
        buf.append(r if math.isfinite(r) else 0.0)
        if len(buf) > window:
            del buf[0]
        bd, state["base"] = base(r, state["base"])
        base_pred = bd[0]
        sig = math.sqrt(max(state["base"].get("v", 0.0), 0.0))
        state["cen"] = _neighbours(buf)
        state["cenc"] = buf[-K:] if len(buf) >= m + K + 1 else None
        alt = _mix(state["cen"], state["h"], sig, base_pred)
        ctrl = _mix(state["cenc"], state["hc"], sig, base_pred) if control else base_pred
        state["pending"] = [base_pred, alt, ctrl]
        if _t(state, "g") > tgate and (not control or _t(state, "gc") > tgate):
            return [alt], state
        return [base_pred], state
    return _leaf


def _orbit_level_extras(kk, joint):
    """Level-aware analogue candidates. joint=False: analog() on the running
    level (integrate outermost), neighbours in LEVEL space. joint=True:
    analog_lc, neighbours by recent changes and the level together."""
    from skaters.conjugate import conjugate as C
    from skaters.leaf import leaf as L
    import pool_transforms as pt
    if joint:
        return [(C(L(k=kk), pt.analog_lc(m=m_, K=8, level_weight=w_), k=kk), 1)
                for m_, w_ in ((0, 1.0), (1, 1.0), (3, 1.0), (3, 4.0))]
    return [(C(C(L(k=kk), pt.analog(m=m_, K=8), k=kk), pt.integrate(), k=kk), 2) for m_ in (1, 3)]


def _orbit_extras(kk):
    from skaters.conjugate import conjugate as C
    from skaters.leaf import leaf as L
    import pool_transforms as pt
    return [(C(L(k=kk), pt.analog(m=m_, K=K_), k=kk), 1) for m_, K_ in ((3, 8), (8, 8), (24, 4))]


# ---- untested pool transforms (queue from the transform audit) ----
# Each entry adds candidate chains to laplace's pool, everything else
# identical, so laplace(+x) against laplace isolates the transform. Ranked by
# prior: level reversion first. pool_transforms.py holds the new ones (h=1).
def _pool_extras(kk):
    from skaters.conjugate import conjugate as C
    from skaters.leaf import leaf as L
    from skaters.transform import ar, drift, ema_transform, grouped_ar, ou_transform, standardize
    from skaters.markov import markov_drift
    import pool_transforms as pt

    def c(*ts):                       # leaf <- ts[0] <- ts[1] ...: ts listed innermost first
        f = L(k=kk)
        for t in ts:
            f = C(f, t, k=kk)
        return f

    return {
        # level mean reversion: OU on the running level of the changes
        "+lou": [(c(ou_transform(kap, a), pt.integrate()), 2)
                 for kap in (0.02, 0.05, 0.15) for a in (0.01, 0.03)]
                + [(c(standardize(0.02), ou_transform(kap, 0.01), pt.integrate()), 3)
                   for kap in (0.02, 0.05, 0.15)],
        # long-lag and grouped autoregression (stationarity-projected, #235)
        "+gar": [(c(grouped_ar(16)), 1), (c(grouped_ar(64)), 1),
                 (c(ar(4)), 1), (c(ar(8, decay=1.0)), 1),
                 (c(standardize(0.02), grouped_ar(16)), 2)],
        # partial reversion of the change toward its running mean
        "+ou": [(c(ou_transform(kap, a)), 1) for kap in (0.3, 0.6, 0.9) for a in (0.005, 0.02)]
               + [(c(ar(1), drift(0.002, 0.001)), 2)],
        # MA(1) on changes (overdifferencing)
        "+ma": [(c(pt.ma1(th)), 1) for th in (-0.6, -0.3, 0.3)]
               + [(c(pt.ma1(th), ema_transform(0.1)), 2) for th in (-0.3,)],
        # outlier-robust level
        "+huber": [(c(pt.huber_ema(a, cc)), 1) for a in (0.05, 0.1, 0.3) for cc in (1.5, 3.0)],
        # per-phase Holt anchor (#113)
        "+ptrend": [(c(pt.phase_trend_anchor(p, 0.2, 0.1)), 1) for p in (7, 12, 24, 52)],
        # two-regime AR(1)
        "+setar": [(c(pt.setar1()), 1), (c(pt.setar1(), ema_transform(0.1)), 2)],
        # regime drift (PR #116, old harness only)
        "markov": [(c(markov_drift()), 1), (c(markov_drift(), ema_transform(0.1)), 2)],
    }


POOL_EXTRAS = ("+lou", "+gar", "+ou", "+ma", "+huber", "+ptrend", "+setar", "markov")


def make_registry(h=1):
    return {
        # forecastability decomposition (#250): unconditional, signed CPS, normalized CPS
        "unc":         lambda ch: _pooled_dists(ch, h, "unc"),
        "cps":         lambda ch: _pooled_dists(ch, h, "cps"),
        "cpsz":        lambda ch: _pooled_dists(ch, h, "cpsz"),
        "unc(250)":    lambda ch: _pooled_dists(ch, h, "unc", 250),
        "cps(250)":    lambda ch: _pooled_dists(ch, h, "cps", 250),
        "cpsz(250)":   lambda ch: _pooled_dists(ch, h, "cpsz", 250),
        "lap_grid":    lambda ch: _lap_rank_dists(ch, h, False),
        "lap_conf":    lambda ch: _lap_rank_dists(ch, h, True),
        "lap_conf(250)": lambda ch: _lap_rank_dists(ch, h, True, 250),
        "laplace":     lambda ch: laplace_dists(ch, h),
        "laplace(s52)": lambda ch: laplace_extra_periods_dists(ch, h, (52,)),   # + annual cycle on weekly data
        "laplace(s168)": lambda ch: laplace_extra_periods_dists(ch, h, (168,)),  # + weekly cycle on hourly data
        # analogue ("orbit") mean candidates in the pool: nearest past windows in delay
        # coordinates vote on the next value; no period supplied (2026-11-30)
        "laplace(+orbit)": lambda ch: laplace_extra_periods_dists(ch, h, (), extra=_orbit_extras),
        "laplace(+orbit+ppl24)": lambda ch: laplace_extra_periods_dists(ch, h, (), extra=_orbit_extras, leaf=lambda k: gated_pool_leaf(k=k, period=24, tgate=2.0, dm_forget=0.99875)),
        # same-phase residual pool as the terminal leaf, SE-gated (2026-11-30)
        "laplace(ppl24t2m800)":  lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: gated_pool_leaf(k=k, period=24, tgate=2.0, dm_forget=0.99875)),
        "laplace(ppl24t15m400)": lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: gated_pool_leaf(k=k, period=24, tgate=1.5, dm_forget=0.9975)),
        "laplace(ppl24t0)":      lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: gated_pool_leaf(k=k, period=24, tgate=-1e9)),  # ungated: the ceiling
        # level-aware analogue candidates: level space alone, and changes + level jointly
        "laplace(+orbitL)":  lambda ch: laplace_extra_periods_dists(ch, h, (), extra=lambda kk: _orbit_level_extras(kk, False)),
        "laplace(+orbitLC)": lambda ch: laplace_extra_periods_dists(ch, h, (), extra=lambda kk: _orbit_level_extras(kk, True)),
        # analogue pool leaf: neighbours by recent residual path, no period (2026-11-30)
        "laplace(apl)":        lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: analog_pool_leaf(k=k)),
        "laplace(apl8)":       lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: analog_pool_leaf(k=k, m=8)),
        "laplace(+orbit+apl)": lambda ch: laplace_extra_periods_dists(ch, h, (), extra=_orbit_extras, leaf=lambda k: analog_pool_leaf(k=k)),
        # + off-phase control key: the gain must be specific to the phase
        "laplace(ppl24c)":        lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: gated_pool_leaf(k=k, period=24, tgate=2.0, dm_forget=0.99875, control=True)),
        "laplace(+orbit+ppl24c)": lambda ch: laplace_extra_periods_dists(ch, h, (), extra=_orbit_extras, leaf=lambda k: gated_pool_leaf(k=k, period=24, tgate=2.0, dm_forget=0.99875, control=True)),
        "HAR-qlike":       lambda ch: har_dists(ch, h, "qlike"),                 # #414: HAR scale, QLIKE fit
        "HAR-mse":         lambda ch: har_dists(ch, h, "mse"),                   # #414: HAR scale, squared-error fit
        "laplace(har)":    lambda ch: har_dists(ch, h, "qlike", inner="laplace"),  # laplace on the HAR-standardised series
        "laplace(har-mse)": lambda ch: har_dists(ch, h, "mse", inner="laplace"),
        "laplace(ss24)":  lambda ch: laplace_seasonal_scale_dists(ch, h, 24),               # seasonal_scale outside laplace
        "laplace(+ss24)": lambda ch: laplace_seasonal_scale_dists(ch, h, 24, inside=True),  # seasonal_scale candidates in the pool
        "laplace(ss24c)": lambda ch: laplace_seasonal_scale_dists(ch, h, 24, center=True),  # phase mean removed too
        "laplace(pd24)": lambda ch: laplace_phase_dispersion_dists(ch, h, (24,)),        # phase dispersion factor, period 24
        "laplace(pd)":   lambda ch: laplace_phase_dispersion_dists(ch, h, (7, 12, 24)),  # period chosen online by likelihood gain
        "laplace(+spool24)": lambda ch: laplace_spool_dists(ch, h, (24,)),      # same-phase pool candidate, period 24
        "laplace(+spool)":   lambda ch: laplace_spool_dists(ch, h, (7, 12, 24)),  # one pool candidate per common period
        "laplace(poolleaf24)": lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_pool_leaf(k=k, periods=(24,))),
        "laplace(poolleaf)":   lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_pool_leaf(k=k, periods=(7, 12, 24))),
        "laplace(psleaf24)":   lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_scale_leaf(k=k, periods=(24,))),
        "laplace(psleaf)":     lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_scale_leaf(k=k, periods=(7, 12, 24))),
        "laplace(pdfast24)":   lambda ch: laplace_phase_dispersion_dists(ch, h, (24,), alpha=0.2, prior=1.0),
        "laplace(pdslow24)":   lambda ch: laplace_phase_dispersion_dists(ch, h, (24,), alpha=0.02, prior=3.0),
        "laplace(pfleaf24)":   lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,))),
        "laplace(pfleaf)":     lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(7, 12, 24))),
        "laplace(pfz24)":      lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01)),
        "laplace(pfz24h)":     lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01, hard=True)),
        "laplace(pfz24t)":     lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01, tgate=2.0)),
        "laplace(pfzt)":       lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(7, 12, 24), pit_z=True, lr=0.01, tgate=2.0)),
        "laplace(pfz24t400)":  lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01, tgate=2.0, dm_forget=0.9975)),
        "laplace(pfz24t15)":   lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01, tgate=1.5, dm_forget=0.995)),
        "laplace(pfz24t15m400)": lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01, tgate=1.5, dm_forget=0.9975)),
        "laplace(pfz24t2m800)":  lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.01, tgate=2.0, dm_forget=0.99875)),
        "laplace(pfz24t400lr2)": lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(24,), pit_z=True, lr=0.02, tgate=2.0, dm_forget=0.9975)),
        "laplace(pfzh)":       lambda ch: laplace_leaf_dists(ch, h, leaf=lambda k: phase_fourier_leaf(k=k, periods=(7, 12, 24), pit_z=True, lr=0.01, hard=True)),
        "laplace(octave)": lambda ch: laplace_extra_periods_dists(ch, h, (), octave=True),
        "laplace(shash)": lambda ch: laplace_extra_periods_dists(ch, h, (), shash_grid=__import__("shash").SHASH_GRID),
        "laplace(f52)": lambda ch: laplace_extra_periods_dists(ch, h, (), fourier=(365.25 / 7,)),   # Fourier annual, weekly data
        "laplace(s52f52)": lambda ch: laplace_extra_periods_dists(ch, h, (52,), fourier=(365.25 / 7,)),
        # untested pool transforms, one arm each (h=1 only)
        **{f"laplace({x})": (lambda x: lambda ch: laplace_extra_periods_dists(
            ch, h, (), extra=lambda kk: _pool_extras(kk)[x]))(x) for x in POOL_EXTRAS},
        "learned":        lambda ch: learned_dists(ch, h, "mixture"),   # #297: laplace at worst
        "learned-expert": lambda ch: learned_dists(ch, h, "expert"),
        **({f"learned({LEARNED_TAG})": lambda ch: learned_dists(ch, h, "mixture"),
            f"learned-expert({LEARNED_TAG})": lambda ch: learned_dists(ch, h, "expert")} if LEARNED_TAG else {}),
        # ablation: laplace without the GPD tail splice (tails.py degenerate-threshold check)
        "laplace(gaussian-tails)": lambda ch: laplace_dists(ch, h, tails="gaussian"),
        "Sundial":     lambda ch: sundial_dists(ch, h),
        "TiRex":       lambda ch: tirex_dists(ch, h),
        "TiRex-2":     lambda ch: tirex2_dists(ch, h),
        "Chronos-2":   lambda ch: chronos2_dists(ch, h),   # #329: 21 native levels
        "TTM-R3":      lambda ch: ttm3_dists(ch, h),       # #329: 90-30 branch, last 90 of the context
        "Moirai-2.0-small": lambda ch: moirai2_dists(ch, h, "small"),   # #329: CC-BY-NC; saw fred_md
        # native-density arms (one step only): the model's own mixture density, no reconstruction
        **({"Moirai-1.0-R-small(native)": lambda ch: moirai1_native(ch, "moirai-1.0-R-small"),
            "Moirai-1.1-R-small(native)": lambda ch: moirai1_native(ch, "moirai-1.1-R-small"),
            "Moirai-MoE-small(native)": lambda ch: moirai1_native(ch, "moirai-moe-1.0-R-small"),
            "Lag-Llama(native)": lambda ch: lagllama_native(ch),
            "Toto-Open-Base-1.0(native)": lambda ch: toto1_native(ch)}
           if h == 1 else {}),
        "TinyCast":    lambda ch: tinycast_dists(ch, h),   # #329
        "TinyCast(flip)": lambda ch: tinycast_dists(ch, h, force_flip_invariance=True),   # as published on GIFT-Eval
        # Toto 2.0 (#329): five sizes, to test the scaling claim at h=1
        **{f"Toto2-{s}": (lambda s: lambda ch: toto2_dists(ch, h, s))(s) for s in TOTO2_REVISIONS},
        # the generous nozzle for the nine-decile #329 models, as TimeH2O(wide) and
        # TimesFM3(wide): log score on nine deciles depends on the reconstruction
        "TiRex-2(wide)":  lambda ch: tirex2_dists(ch, h, recon=_wide_recon()),
        "TTM-R3(wide)":   lambda ch: ttm3_dists(ch, h, recon=_wide_recon()),
        "Moirai-2.0-small(wide)": lambda ch: moirai2_dists(ch, h, "small", recon=_wide_recon()),
        "TinyCast(wide)": lambda ch: tinycast_dists(ch, h, recon=_wide_recon()),
        **{f"Toto2-{s}(wide)": (lambda s: lambda ch: toto2_dists(ch, h, s, recon=_wide_recon()))(s)
           for s in TOTO2_REVISIONS},
        # Simons (Abel AI Lab, 2026-11): four sizes, tight and wide
        **{f"Simons-{s}": (lambda s: lambda ch: simons_dists(ch, h, s))(s) for s in SIMONS_REVISIONS},
        **{f"Simons-{s}(wide)": (lambda s: lambda ch: simons_dists(ch, h, s, recon=_wide_recon()))(s)
           for s in SIMONS_REVISIONS},
        # ci-proto (Continuous Intelligence, 2026-11-11); licence asks attribution for derived releases
        "ci-proto":       lambda ch: ciproto_dists(ch, h),
        "ci-proto(wide)": lambda ch: ciproto_dists(ch, h, recon=_wide_recon()),
        "iAmTime-base":   lambda ch: iamtime_dists(ch, h),   # 21 native levels
        "TimeSSM-2.5M":   lambda ch: timessm_dists(ch, h),
        "TimeSSM-2.5M(wide)": lambda ch: timessm_dists(ch, h, recon=_wide_recon()),
        "Hirondel-7M":    lambda ch: hirondel_dists(ch, h),
        "Hirondel-7M(wide)": lambda ch: hirondel_dists(ch, h, recon=_wide_recon()),
        # Tafsut (Huawei GTS + EURECOM, 2026-08), univariate base, tight and wide
        "Tafsut-base":       lambda ch: tafsut_dists(ch, h, "base"),
        "Tafsut-base(wide)": lambda ch: tafsut_dists(ch, h, "base", recon=_wide_recon()),
        # ChakraTS-OS-10M (YHat Labs; PR #418 by the vendor): nine deciles tight, and all 21 native levels
        "ChakraTS-OS-10M":      lambda ch: chakrats_dists(ch, h),
        "ChakraTS-OS-10M(q21)": lambda ch: chakrats_dists(ch, h, "q21"),
        # EXAONE Forecast for Finance 1.0 (LG AI Research): nine deciles tight, and all 21 native levels
        "EXAONE-Finance-1.0":      lambda ch: exaone_dists(ch, h),
        "EXAONE-Finance-1.0(q21)": lambda ch: exaone_dists(ch, h, "q21"),
        # Cisco Time Series Model 1.5: its 15 native levels
        "CiscoTSM-1.5(q15)": lambda ch: cisco_dists(ch, h),
        # Bantham (digiLab): its 11 native quantile levels
        "Bantham-1.2M(q11)": lambda ch: bantham_dists(ch, h, "1.2M"),
        "Bantham-4.7M(q11)": lambda ch: bantham_dists(ch, h, "4.7M"),
        "Bantham-4.7M-backbone(q11)": lambda ch: bantham_dists(ch, h, "4.7M", guided=False),   # the graph without its guide
        # Chronos-3 (Amazon): its 103 native quantile levels
        "Chronos-3-base(q103)":  lambda ch: chronos3_dists(ch, h, "base"),
        "Chronos-3-small(q103)": lambda ch: chronos3_dists(ch, h, "small"),
        "Chronos-3-large(q103)": lambda ch: chronos3_dists(ch, h, "large"),
        "Chronos-3-mini(q103)":  lambda ch: chronos3_dists(ch, h, "mini"),
        "Chronos-3-tiny(q103)":  lambda ch: chronos3_dists(ch, h, "tiny"),
        # PathFM 300M (Caltech and AWS): sample paths, as a KDE (as Sundial) and as 21 sample quantiles
        "PathFM-300M":      lambda ch: pathfm_dists(ch, h, "kde"),
        "PathFM-300M(q21)": lambda ch: pathfm_dists(ch, h, "q21"),
        # Granite PatchTST-FM r2 (IBM): native 99 levels (fair arm) and nine deciles tight/wide
        "PatchTST-FM-r2(q99)": lambda ch: patchtstfm_dists(ch, h, "r2", "q99"),
        "PatchTST-FM-r2":      lambda ch: patchtstfm_dists(ch, h, "r2", "q9"),
        "PatchTST-FM-r2(wide)": lambda ch: patchtstfm_dists(ch, h, "r2", "q9", recon=_wide_recon()),
        # Tabby-Pretrain (Huawei Paris): native 99 levels (fair) and nine deciles tight/wide
        "Tabby-Pretrain(q99)":  lambda ch: tabby_dists(ch, h, "Pretrain", "q99"),
        "Tabby-Pretrain":       lambda ch: tabby_dists(ch, h, "Pretrain", "q9"),
        "Tabby-Pretrain(wide)": lambda ch: tabby_dists(ch, h, "Pretrain", "q9", recon=_wide_recon()),
        # Yug (Birla AI Labs): nine sampled quantiles, tight and wide
        "Yug":       lambda ch: yug_dists(ch, h),
        "Yug(wide)": lambda ch: yug_dists(ch, h, recon=_wide_recon()),
        # CITRAS-FM (Hitachi), nine quantiles, tight and wide
        "CITRAS-FM":       lambda ch: citras_dists(ch, h),
        "CITRAS-FM(wide)": lambda ch: citras_dists(ch, h, recon=_wide_recon()),
        # TS-ICL (EDF): native 99 levels (fair) and nine deciles tight/wide
        "TS-ICL(q99)":  lambda ch: tsicl_dists(ch, h, "q99"),
        "TS-ICL":       lambda ch: tsicl_dists(ch, h, "q9"),
        "TS-ICL(wide)": lambda ch: tsicl_dists(ch, h, "q9", recon=_wide_recon()),
        "TS-ICL-v2(q99)": lambda ch: tsicl_dists(ch, h, "q99", version=2),
        # Fit2Mix (point forecasts): laplace on its residual stream
        "Fit2Mix~lap": _resid_sandwich(fit2mix_point_dists, h),
        # timing only: one Fit2Mix point forecast per call (~lap re-forecasts its warm-up)
        "Fit2Mix(point)": lambda ch: fit2mix_point_dists(ch, h),
        # Fluxa (aira-holding): three quantiles, float and quantisation-aware weights
        "Fluxa-30K(wide)": lambda ch: fluxa_dists(ch, h, "30K"),
        "Fluxa-6K(wide)": lambda ch: fluxa_dists(ch, h, "6K"),
        "Fluxa-30K-QAT(wide)": lambda ch: fluxa_dists(ch, h, "30K", quantized=True),
        "Fluxa-6K-QAT(wide)": lambda ch: fluxa_dists(ch, h, "6K", quantized=True),
        # Kairos 50M, nine deciles, tight and wide
        "Kairos-50m":       lambda ch: kairos_dists(ch, h, "50m"),
        "Kairos-50m(wide)": lambda ch: kairos_dists(ch, h, "50m", recon=_wide_recon()),
        # Timer-S1 (MoE, bf16 on CPU), nine deciles, tight and wide
        "Timer-S1":       lambda ch: timers1_dists(ch, h),
        "Timer-S1(wide)": lambda ch: timers1_dists(ch, h, recon=_wide_recon()),
        # Conformal Seasonal Pools (Manokhin 2026), the author's package, refit every step
        "CSP":         lambda ch: csp_dists(ch, h),
        "CSP(paper)":  lambda ch: csp_dists(ch, h, "paper"),
        # CSP in conjunction with laplace: the wrappers the foundation models get
        # (vincentize, laplace's residual scale, PIT recalibration, the online
        # log-score portfolio that tilts toward laplace until CSP earns weight)
        "CSP+lap":     _sandwich(csp_dists, h),
        "CSP~lap":     _resid_sandwich(csp_dists, h),
        "CSP@lap":     pit_sandwich(csp_dists, h),
        "CSP&lap":     portfolio_sandwich(csp_dists, h=h),
        # Timestral (#282): four checkpoints on the nine deciles with the TiRex-2
        # reconstruction, plus the 28M on all 21 native levels
        "Timestral-5M":   lambda ch: timestral_dists(ch, h, "5M"),
        "Timestral-28M":  lambda ch: timestral_dists(ch, h, "28M"),
        "Timestral-123M": lambda ch: timestral_dists(ch, h, "123M"),
        "Timestral-209M": lambda ch: timestral_dists(ch, h, "209M"),
        "Timestral-5M(q21)":   lambda ch: timestral_dists(ch, h, "5M", "q21"),
        "Timestral-28M(q21)":  lambda ch: timestral_dists(ch, h, "28M", "q21"),
        "Timestral-123M(q21)": lambda ch: timestral_dists(ch, h, "123M", "q21"),
        "Timestral-209M(q21)": lambda ch: timestral_dists(ch, h, "209M", "q21"),
        # t0-gamma (#287): native 21 levels (primary), nine-decile subset, and the
        # vendor's sign-flip averaging as a named ablation
        "t0-gamma(q21)":     lambda ch: t0_dists(ch, h, "q21"),
        "t0-gamma":          lambda ch: t0_dists(ch, h, "q9"),
        "t0-gamma(q21+sym)": lambda ch: t0_dists(ch, h, "q21", symmetric_averaging=True),
        # TimeH2O (#298): nine native deciles, tight and generous reconstructions
        "TimeH2O-v1":            lambda ch: timeh2o_dists(ch, h, "v1"),
        "TimeH2O-v1(wide)":      lambda ch: timeh2o_dists(ch, h, "v1", recon=_wide_recon()),
        # fed the LEVEL, same change target (arm names cannot contain commas)
        "TimeH2O-v1(levels)":      lambda ch: timeh2o_dists(ch, h, "v1", levels=True),
        "TimeH2O-v1(levels+wide)": lambda ch: timeh2o_dists(ch, h, "v1", recon=_wide_recon(), levels=True),
        "Chronos-2(levels)":       lambda ch: chronos2_dists(ch, h, levels=True),
        "TimeH2O-v1-tiny":       lambda ch: timeh2o_dists(ch, h, "v1-tiny"),
        "TimeH2O-v1-tiny(wide)": lambda ch: timeh2o_dists(ch, h, "v1-tiny", recon=_wide_recon()),
        # Kumo Tabular (#294): regressor on its native quantiles (21 and 99 levels),
        # and the TabFM clf8 replication, small and large checkpoints
        "Kumo-large-reg(q21)": lambda ch: kumo_dists(ch, h, "large", "reg(q21)"),
        "Kumo-large-reg(q99)": lambda ch: kumo_dists(ch, h, "large", "reg(q99)"),
        "Kumo-small-reg(q21)": lambda ch: kumo_dists(ch, h, "small", "reg(q21)"),
        "Kumo-small-reg(q99)": lambda ch: kumo_dists(ch, h, "small", "reg(q99)"),
        "Kumo-large-clf8":     lambda ch: kumo_dists(ch, h, "large", "clf8"),
        "Kumo-small-clf8":     lambda ch: kumo_dists(ch, h, "small", "clf8"),
        "flowstate":   lambda ch: flowstate_dists(ch, h),
        "TabPFN":      lambda ch: tabpfn_dists(ch, h),
        "PyMC":        lambda ch: pymc_dists(ch, h),
        "laplace@PyMC": lambda ch: lap_pymc_sandwich(ch, h),   # laplace base, PyMC on its normal scores
        "NPTS":        lambda ch: npts_dists(ch, h),
        # classical baselines, refit every step (as online as laplace)
        "AutoARIMA":   lambda ch: statsforecast_dists(ch, h, "AutoARIMA"),
        "AutoETS":     lambda ch: statsforecast_dists(ch, h, "AutoETS"),
        "AutoTheta":   lambda ch: statsforecast_dists(ch, h, "AutoTheta"),
        "GARCH-t":     lambda ch: garch_t_dists(ch, h),
        # smooth package (issue #411), refit every step like the statsforecast arms
        **{f"smooth-{s}": (lambda s: lambda ch: smooth_dists(ch, h, s))(s) for s in SMOOTH_MODELS},
        "Chronos":     lambda ch: fs.chronos_dists(ch, h),
        "TimesFM":     lambda ch: fs.timesfm_dists(ch, h),
        "TimesFM3":    lambda ch: fs.timesfm3_dists(ch, h),
        # same forecasts, the widest reconstruction in nozzles.py (issue #269): the
        # reconstruction most favourable to TimesFM3 on the nozzle study's sample
        "TimesFM3(wide)": lambda ch: fs.timesfm3_dists(ch, h, recon=__import__("nozzles").nozzle_wide),
        "Chronos(wide)":  lambda ch: fs.chronos_dists(ch, h, recon=__import__("nozzles").nozzle_wide),
        "TimesFM(wide)":  lambda ch: fs.timesfm_dists(ch, h, recon=__import__("nozzles").nozzle_wide),
        "TiRex(wide)":    lambda ch: tirex_dists(ch, h, recon=__import__("nozzles").nozzle_wide),
        "flowstate(wide)": lambda ch: flowstate_dists(ch, h, recon=__import__("nozzles").nozzle_wide),
        "TimesFM+lap": _sandwich(fs.timesfm_dists, h),
        "TimesFM3+lap": _sandwich(fs.timesfm3_dists, h),
        "TiRex+lap":   _sandwich(tirex_dists, h),
        "Chronos+lap": _sandwich(fs.chronos_dists, h),
        # adaptive: FM location + laplace conditional scale/tails on the residual
        "TimesFM~lap": _resid_sandwich(fs.timesfm_dists, h),
        "TimesFM3~lap": _resid_sandwich(fs.timesfm3_dists, h),
        "TiRex~lap":   _resid_sandwich(tirex_dists, h),
        "Chronos~lap": _resid_sandwich(fs.chronos_dists, h),
        # PIT recalibration: laplace predicts in the FM's own CDF space, then inverts
        "TimesFM@lap": pit_sandwich(fs.timesfm_dists, h),
        "TimesFM3@lap": pit_sandwich(fs.timesfm3_dists, h),
        "TiRex@lap":   pit_sandwich(tirex_dists, h),
        "Chronos@lap": pit_sandwich(fs.chronos_dists, h),
        # never-worse portfolio: laplace + PIT-recalibrated FM, online log-score blend
        "TimesFM&lap": portfolio_sandwich(fs.timesfm_dists, h=h),
        "TimesFM3&lap": portfolio_sandwich(fs.timesfm3_dists, h=h),
        "TiRex&lap":   portfolio_sandwich(tirex_dists, h=h),
        # sandwiches on the fair bases (native 21 levels / generous reconstruction)
        **_fair_sandwiches(h),
        "Chronos&lap": portfolio_sandwich(fs.chronos_dists, h=h),
        # memoized like the fair bases: one ADVI fit sequence serves +/& (scored
        # window) and one serves ~/@ (warm-up-extended window) per series
        "PyMC+lap":    _sandwich(_memoized(pymc_dists, "PyMC"), h),
        "PyMC~lap":    _resid_sandwich(_memoized(pymc_dists, "PyMC"), h),
        "PyMC@lap":    pit_sandwich(_memoized(pymc_dists, "PyMC"), h),
        "PyMC&lap":    portfolio_sandwich(_memoized(pymc_dists, "PyMC"), h=h),
        "NPTS&lap":    portfolio_sandwich(npts_dists, h=h),
        # conformal methods for time series: wrappers on laplace and AutoARIMA
        # (id, roll, nexcp, aci, pid) and Vovk's histogram predictive system
        **__import__("conformal_arms").registry(h),
    }


REGISTRY = make_registry(1)


def make_multilead_registry(K):
    """Multi-lead arms: ``name(kK)`` -> fn(ch) returning {lead j: list of TEST Dists}
    for j = 1..K, from one K-step request per origin. Each uses exactly the model
    call and reconstruction of its per-lead arm ``name`` in make_registry(j), so
    any difference between ``name`` at lead j and ``name(kK)`` at lead j is the
    model's own inconsistency across requested horizons."""
    spacing = lambda: float(os.environ.get("FM_Q_SPACING", "0.5"))
    fb = lambda lv, row: fixed_bandwidth_quantile_dist(lv, row, spacing_multiplier=spacing())
    wide = lambda lv, row: _wide_recon()(lv, row)
    tag = f"(k{K})"
    return {
        "laplace" + tag: lambda ch: laplace_multilead(ch, K),
        "Chronos-2" + tag: lambda ch: multilead_quantile_dists(
            ch, K, lambda c, k: chronos2_quantiles_from_contexts(c, h=k, all_steps=True), LEVELS21, fb),
        "Timestral-209M(q21)" + tag: lambda ch: multilead_quantile_dists(
            ch, K, lambda c, k: timestral_quantiles_from_contexts(c, h=k, size="209M", all_steps=True),
            LEVELS21, fb),
        "TimeH2O-v1(wide)" + tag: lambda ch: multilead_quantile_dists(
            ch, K, lambda c, k: timeh2o_quantiles_from_contexts(c, h=k, size="v1", all_steps=True),
            LEVELS9, wide),
        "TiRex(wide)" + tag: lambda ch: multilead_quantile_dists(ch, K, tirex_quantiles_all, LEVELS9, wide),
    }
