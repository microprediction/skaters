"""Rolling origins, lead selection and isolated sampling for the checkpoint arms."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import arm_adapters as aa
import sampled_checkpoints as sc


def test_samples_use_only_the_context_at_each_origin(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    class Probe:
        def predict(self, x, prediction_length, num_samples):
            calls.append(x.clone())
            # Distinct lead offsets expose accidental scoring of lead one.
            return (x[:, -1, None, None] + 100 * torch.arange(prediction_length)[None, None, :]
                    + torch.rand(len(x), num_samples, 1))

    monkeypatch.setattr(sc, "_chronos", lambda: Probe())
    monkeypatch.setattr(sc.fs, "CTX", 4)
    monkeypatch.setattr(sc.fs, "TEST", 3)
    monkeypatch.setattr(sc.fs, "NUM_SAMPLES", 16)
    method = aa.make_registry(2)[sc.CHRONOS]
    series = list(range(10))
    state = torch.get_rng_state()
    first = method(series)
    second = method(series)
    assert torch.equal(torch.get_rng_state(), state)
    assert calls[0].tolist() == [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]]
    np.testing.assert_equal([x.mean for x in first], [x.mean for x in second])
    assert all(105 + i < dist.mean < 106 + i for i, dist in enumerate(first))


def test_registry_distinguishes_all_three_moirai_checkpoints():
    assert set(sc.MOIRAI) <= aa.make_registry(1).keys()
    assert len({revision for _, revision in sc.MOIRAI.values()}) == 3
