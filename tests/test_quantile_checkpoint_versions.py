"""Sibling checkpoints must retain their own weights within a single runner."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import arm_adapters as aa


def test_beta_and_gamma_share_protocol_but_not_weights(monkeypatch):
    torch = pytest.importorskip("torch")
    loads = []

    class Fake(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, model_id, revision):
            loads.append((model_id, revision))
            model = cls()
            model.shift = len(loads)
            return model

        def predict(self, values, horizon, quantile_levels, **flags):
            assert flags == dict(trim_leading_missing=True, symmetric_averaging=False,
                                 clip_nonnegative=False, snap_integers=False)
            grid = torch.tensor(quantile_levels) + self.shift
            return SimpleNamespace(quantiles=grid.expand(len(values), horizon, -1), quantile_levels=quantile_levels)

    monkeypatch.setitem(sys.modules, "t0", SimpleNamespace(T0Forecaster=Fake))
    monkeypatch.setattr(aa, "_t0", {})
    values = np.ones((2, 128), dtype="float32")
    gamma = aa.t0_quantiles_from_contexts(values)
    beta = aa.t0_quantiles_from_contexts(values, version="beta")
    np.testing.assert_allclose(beta, gamma + 1)
    np.testing.assert_equal(aa.t0_quantiles_from_contexts(values), gamma)
    assert loads == [aa.T0_CHECKPOINTS["gamma"], aa.T0_CHECKPOINTS["beta"]]


def test_granite_and_research_keep_their_own_deciles(monkeypatch):
    torch = pytest.importorskip("torch")
    loads = []

    class Fake(torch.nn.Module):
        config = SimpleNamespace(quantiles=aa.LEVELS9)

        @classmethod
        def from_pretrained(cls, model_id, revision):
            loads.append((model_id, revision))
            model = cls()
            model.shift = len(loads)
            return model

        def forward(self, past_values, prediction_length, batch_first, scale_factor):
            assert batch_first and scale_factor == 1.0
            q = torch.tensor(aa.LEVELS9)[None, :, None, None] + self.shift
            return SimpleNamespace(quantile_outputs=q.expand(len(past_values), -1, prediction_length, 1))

    monkeypatch.setitem(sys.modules, "tsfm_public.models.flowstate", SimpleNamespace(FlowStateForPrediction=Fake))
    monkeypatch.setattr(aa, "_flowstate", {})
    monkeypatch.setattr(aa.fs, "TEST", 2)
    series = list(range(aa.fs.CTX + 3))
    reg = aa.make_registry(1)
    base = reg["flowstate"](series)
    granite = reg["Granite-FlowState-r1.1"](series)
    wide = reg["Granite-FlowState-r1.1(wide)"](series)
    assert loads == [aa.FLOWSTATE_CHECKPOINTS["research"], aa.FLOWSTATE_CHECKPOINTS["granite"]]
    assert len(base) == len(granite) == len(wide) == 2
    assert granite[0].mean - base[0].mean == pytest.approx(1.)
