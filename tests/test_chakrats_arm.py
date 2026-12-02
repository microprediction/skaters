"""ChakraTS-OS-10M benchmark arm (foundationalprediction#16): the pinned checkpoint, the registry entries and the
explicit forecast settings. The model itself is only exercised when yhatmodels is installed (the .venv-chakrats
environment) and its licence has been accepted (YHAT_MODELS_TOKEN, or weights already in the cache)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))

aa = pytest.importorskip("arm_adapters")


def test_checkpoint_is_pinned():
    assert aa.CHAKRATS_MODEL_ID == "yhatlabs/ChakraTS-OS-10M"
    assert len(aa.CHAKRATS_MODEL_REVISION) == 40


def test_registry_exposes_the_arms():
    reg = aa.make_registry(1)
    assert "ChakraTS-OS-10M" in reg and "ChakraTS-OS-10M(q21)" in reg


def _model_or_skip():
    """Skips only when a prerequisite is missing: the package, the licence acceptance, or the weights download
    (huggingface_hub's network and cache errors are OSErrors). Adapter and forecast errors fail the tests."""
    pytest.importorskip("yhatmodels")
    from yhatmodels.errors import LicenseNotAcceptedError
    try:
        return aa.chakrats_quantiles_from_contexts(np.zeros((1, 32), np.float32) + 1.0)
    except (LicenseNotAcceptedError, OSError) as e:
        pytest.skip(f"ChakraTS-OS-10M weights not available here (licence or download): {e}")


def test_forecast_is_sound_on_signed_changes():
    _model_or_skip()
    rng = np.random.default_rng(0)
    ctx = rng.standard_normal((2, 128)).astype(np.float32)   # signed, mean zero
    q = aa.chakrats_quantiles_from_contexts(ctx, h=1)
    assert q.shape == (2, 21)
    assert np.all(np.diff(q, axis=1) >= 0)
    assert np.all(q[:, 0] < 0)                                # a negative lower tail
    q3 = aa.chakrats_quantiles_from_contexts(ctx, h=3)
    assert q3.shape == (2, 21) and np.all(np.isfinite(q3))


def test_clip_and_snap_are_off():
    _model_or_skip()
    rng = np.random.default_rng(1)
    # never negative and integer valued: the model's defaults would clip at zero and round
    ctx = rng.integers(0, 4, size=(2, 128)).astype(np.float32)
    q = aa.chakrats_quantiles_from_contexts(ctx, h=1)
    assert np.any(q != np.round(q))                           # not snapped to integers
    assert np.any(q[:, 0] < 0)                                # not clipped at zero
