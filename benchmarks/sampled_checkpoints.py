"""Original Chronos-T5 and Moirai small checkpoints, scored from predictive draws."""
from functools import lru_cache, partial

import numpy as np

import foundation_study as fs

MOIRAI = {
    "Moirai-1.0-R-small": ("Salesforce/moirai-1.0-R-small", "f5bd5d01f0d67de856107d43abdd637380aae0a3"),
    "Moirai-1.1-R-small": ("Salesforce/moirai-1.1-R-small", "0c24ab99db2c1a70ea2a0fc03bf113329772ac64"),
    "Moirai-MoE-1.0-R-small": ("Salesforce/moirai-moe-1.0-R-small", "deabb2c17d2b5c5a1c13d522473beb29ff354c3f"),
}
CHRONOS = "Chronos-T5-small"
CHRONOS_REVISION = "a971ba21945c4f1796b17a91fe69214b5f4ad472"


@lru_cache(maxsize=1)
def _chronos():
    from chronos import ChronosPipeline

    return ChronosPipeline.from_pretrained("amazon/chronos-t5-small", revision=CHRONOS_REVISION,
                                          device_map="cpu")


@lru_cache(maxsize=len(MOIRAI))
def _moirai(name):
    if name == "Moirai-MoE-1.0-R-small":
        from uni2ts.model.moirai_moe import MoiraiMoEForecast as Forecast, MoiraiMoEModule as Module
        patch_size = 16  # the only patch size in the sparse checkpoint
    else:
        from uni2ts.model.moirai import MoiraiForecast as Forecast, MoiraiModule as Module
        patch_size = 8   # identical for both dense checkpoints, as in the pilot
    model_id, revision = MOIRAI[name]
    return Forecast, Module.from_pretrained(model_id, revision=revision).eval(), patch_size


def sample_dists(ch, h, name):
    import torch

    if h < 1:
        raise ValueError("h must be positive")
    if fs.DEVICE != "cpu":
        raise ValueError("these sampling arms use the CPU benchmark protocol")
    contexts = fs._ctx_batch(ch[:len(ch) - h + 1])
    samples = fs.NUM_SAMPLES
    if samples < 2:
        raise ValueError("sample density reconstruction requires FM_SAMPLES >= 2")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        if name == CHRONOS:
            model = _chronos()
            torch.random.default_generator.manual_seed(0)
            # T5 expands each context into one decoder batch per sampled path.
            # Bound the peak memory at the canonical 64 rolling origins.
            paths = torch.cat([model.predict(chunk, prediction_length=h, num_samples=samples)
                               for chunk in contexts.split(4)], dim=0)
        else:
            forecast, module, patch_size = _moirai(name)
            model = forecast(module=module, prediction_length=h, context_length=contexts.shape[1],
                             target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
                             patch_size=patch_size, num_samples=samples).eval()
            values = contexts.unsqueeze(-1)
            torch.random.default_generator.manual_seed(0)
            paths = model(past_target=values, past_observed_target=torch.ones_like(values, dtype=torch.bool),
                          past_is_pad=torch.zeros_like(contexts, dtype=torch.bool))
        if paths.shape != (len(contexts), samples, h):
            raise ValueError(f"{name} returned unexpected sample shape {tuple(paths.shape)}")
        draws = paths[:, :, h - 1].cpu().numpy()
    if not np.isfinite(draws).all():
        raise ValueError(f"{name} returned nonfinite samples")
    return [fs.sample_dist(row) for row in draws]


def registry(h):
    return {name: partial(sample_dists, h=h, name=name) for name in (*MOIRAI, CHRONOS)}
