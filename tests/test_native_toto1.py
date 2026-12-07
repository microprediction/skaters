"""toto1_native reads the next-step predictive from the right position: its mean
equals the one-step mean of the vendor's own TotoForecaster on the same context.
Runs only where toto-ts is installed (.venv-toto1)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
torch = pytest.importorskip("torch")
pytest.importorskip("toto")


def test_next_step_position_matches_vendor_mean():
    import arm_adapters as aa
    from toto.data.util.dataset import MaskedTimeseries
    from toto.inference.forecaster import TotoForecaster
    from toto.model.toto import Toto
    rng = np.random.default_rng(3)
    ctx = np.cumsum(rng.normal(size=aa.CTX)).astype(np.float32) * 0.1 + 0.05 * rng.normal(size=aa.CTX).astype(np.float32)
    m = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0", revision=aa.TOTO1_REVISION).eval()
    bb = m.model
    p = int(bb.patch_embed.stride)
    x = torch.tensor(ctx).view(1, 1, -1)
    with torch.no_grad():
        base, loc, scale = bb(inputs=x, input_padding_mask=torch.ones_like(x, dtype=torch.bool),
                              id_mask=torch.zeros_like(x), kv_cache=None, scaling_prefix_length=aa.CTX)
        ours = float(TotoForecaster.create_affine_transformed(base, loc, scale).mean[0, 0, -p])
        ts = torch.arange(aa.CTX).view(1, 1, -1) * 60
        inputs = MaskedTimeseries(series=x, padding_mask=torch.ones_like(x, dtype=torch.bool),
                                  id_mask=torch.zeros_like(x), timestamp_seconds=ts,
                                  time_interval_seconds=torch.full((1, 1), 60))
        fc = TotoForecaster(bb).forecast(inputs, prediction_length=1, num_samples=None)
    assert abs(float(fc.mean[0, 0, 0]) - ours) < 1e-5 * max(1.0, abs(ours))
