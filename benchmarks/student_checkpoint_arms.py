"""One-step CPU distributions from Lag-Llama and Datadog Toto 1.0."""
from functools import lru_cache

import os

import numpy as np

import foundation_study as fs

LAG_REVISION = "72dcfc29da106acfe38250a60f4ae29d1e56a3d9"
TOTO_REVISION = "0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5"


@lru_cache(maxsize=1)
def _lag_model():
    import torch
    from gluonts.torch.distributions import StudentTOutput
    from gluonts.torch.modules.loss import NegativeLogLikelihood
    from huggingface_hub import hf_hub_download
    from lag_llama.model.module import LagLlamaModel

    path = hf_hub_download("time-series-foundation-models/Lag-Llama", "lag-llama.ckpt", revision=LAG_REVISION)
    with torch.serialization.safe_globals([StudentTOutput, NegativeLogLikelihood, set]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kwargs = dict(checkpoint["hyper_parameters"]["model_kwargs"], context_length=fs.CTX)
    model = LagLlamaModel(**kwargs)
    model.load_state_dict({k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()})
    return model.eval()


def lag_llama_dists(ch):
    """The value-only corpus has no dates. Advance a relative calendar at its declared frequency."""
    import pandas as pd
    import torch
    from gluonts.time_feature import time_features_from_frequency_str
    from student_mixture import StudentMixture

    if fs.DEVICE != "cpu":
        raise ValueError("the native Lag-Llama arm runs on CPU")
    freq = {"daily": "B", "weekly": "W", "monthly": "M", "m4-hourly": "h"}[os.environ["ARM_CORPUS"]]
    dates = pd.period_range("2000-01-03", periods=len(ch), freq=freq)
    calendar = np.column_stack([feature(dates) for feature in time_features_from_frequency_str("s")])
    x = fs._ctx_batch(ch)
    times = torch.tensor(calendar, dtype=x.dtype)
    start = len(ch) - len(x)
    features = torch.stack([times[i-fs.CTX:i] for i in range(start, len(ch))])
    model = _lag_model()
    # Keep the checkpoint's trained lag ordering. Older-than-context values
    # and calendar features get the same left padding as the upstream splitter.
    lag = max(model.lags_seq)
    pad = torch.nn.functional.pad
    with torch.inference_mode():
        params, loc, scale = model(past_target=pad(x, (lag, 0)),
                                   past_observed_values=pad(torch.ones_like(x), (lag, 0)),
                                   past_time_feat=pad(features, (0, 0, lag, 0)),
                                   future_time_feat=times[start:, None, :])
        dist = model.distr_output.distribution([p[:, -1:] for p in params], loc, scale)
        base = dist.base_dist
        means = dist.loc + dist.scale * base.loc
        scales = dist.scale * base.scale
    return [StudentMixture([1.], df, mu, sigma) for df, mu, sigma in
            zip(base.df.flatten().tolist(), means.flatten().tolist(), scales.flatten().tolist())]


@lru_cache(maxsize=1)
def _toto_model():
    from huggingface_hub import snapshot_download
    from toto.model.toto import Toto

    path = snapshot_download("Datadog/Toto-Open-Base-1.0", revision=TOTO_REVISION,
                             allow_patterns=["config.json", "model.safetensors"])
    return Toto.load_from_checkpoint(path, map_location="cpu", strict=True).model.eval()


def toto1_dists(ch):
    import torch
    from toto.data.util.dataset import pad_array, pad_id_mask
    from toto.inference.forecaster import TotoForecaster
    from student_mixture import StudentMixture

    if fs.DEVICE != "cpu":
        raise ValueError("the native Toto arm runs on CPU")
    backbone = _toto_model()
    stride = backbone.patch_embed.stride
    x = fs._ctx_batch(ch).unsqueeze(1)
    with torch.inference_mode():
        values = pad_array(x, stride)
        output = backbone(inputs=values, input_padding_mask=pad_array(torch.ones_like(x, dtype=torch.bool), stride),
                          id_mask=pad_id_mask(torch.zeros_like(x, dtype=torch.int), stride),
                          scaling_prefix_length=values.shape[-1])
        dist = TotoForecaster.create_affine_transformed(output.distribution, output.loc, output.scale)
        # Upstream forecasts the final stride. Its first position is lead one.
        components = dist.base_dist.component_distribution
        idx = (slice(None), 0, -stride)
        weights = dist.base_dist.mixture_distribution.probs[idx]
        df, loc, scale = components.df[idx], components.loc[idx], components.scale[idx]
        shift = dist.loc.expand(dist.base_dist.batch_shape)[idx][:, None]
        unit = dist.scale.expand(dist.base_dist.batch_shape)[idx][:, None]
        means = shift + unit * loc
        scales = unit * scale
    return [StudentMixture(*row) for row in zip(weights.numpy(), df.numpy(), means.numpy(), scales.numpy())]


def registry(h):
    if h != 1:
        return {}
    return {"Lag-Llama(relative-calendar)": lag_llama_dists, "Toto-1.0-native": toto1_dists}
