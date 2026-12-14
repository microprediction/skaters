"""Generate the per-model 'Foundational' pages and sweep the site nav.

One page per foundation model (docs/foundation/<slug>.html), each a full workup
from the canonical week-study summaries: a standalone head-to-head vs Laplace
per stratum, a star plot (not-worse rate across the five strata, one polygon per
variant), and the collaborative sandwich/sidecar results where those arms exist.
The pages are DATA-DRIVEN and regenerate from the live summaries, so re-running
this refreshes them as the study deepens. It also rewrites the <nav> block in
every docs page so the site menu stays consistent.

    PYTHONPATH=src:benchmarks .venv-sota/bin/python benchmarks/foundation_pages.py
"""
from __future__ import annotations
import collections
import csv
import json
import math
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
FDIR = os.path.join(DOCS, "foundation")
BENCH = os.path.dirname(os.path.abspath(__file__))
PREDS = os.path.join(BENCH, "preds")
TEST = int(os.environ.get("FM_TEST", 64))   # rolling one-step test window, as foundation_study.TEST

# Radar regime axes, matching the site's challenges radar exactly
# (make_challenges_radar.py): six axes, the M4-hourly stratum split into soft
# waveforms (first 180 series in corpus order) and hard waveforms (the rest).
# Tuple: (axis label, study key, m4 block or None).
RADAR_AXES = [
    ("economic (daily)", "daily:econ",     None),
    ("weekly cycles",    "weekly:econ",    None),
    ("yearly cycles",    "monthly:econ",   None),
    ("soft waveforms",   "m4-hourly:econ", "soft"),
    ("hard waveforms",   "m4-hourly:econ", "hard"),
    ("price / returns",  "daily:price",    None),
]

# (csv study key, short radar axis label, long stratum label)
STRATA = [
    ("daily:econ",     "daily econ", "economic change-series, business-daily"),
    ("weekly:econ",    "weekly",     "economic change-series, weekly"),
    ("monthly:econ",   "monthly",    "economic change-series, monthly (annual cycle)"),
    ("m4-hourly:econ", "seasonal",   "M4 hourly, strongly seasonal"),
    ("daily:price",    "price",      "asset prices and returns, daily"),
]

def _fixed_tight(arm):
    """Text for a #329 model's tight arm: nine deciles through the fixed-bandwidth
    reconstruction (half the local quantile spacing), as in arm_adapters."""
    return (f"<h3>Tight reconstruction</h3><p>Arm <code>{arm}</code>: the same nine deciles "
            f"through the fixed-bandwidth reconstruction, with a bandwidth of half the local "
            f"quantile spacing. It is shown for comparison with the headline arm.</p>")


MODELS = {
    "chronos": dict(name="Chronos", key="Chronos(wide)", tight_key="Chronos", vendor="Amazon",
                    license="Apache-2.0", arms=True,
                    blurb="Chronos tokenizes a series into a fixed vocabulary and "
                          "forecasts it autoregressively, like a language model over "
                          "quantized values.",
                    note="Reused from the earlier foundation study; run zero-shot on the "
                         "one-step change series.",
                    links=[
                        ("GitHub", "https://github.com/amazon-science/chronos-forecasting"),
                        ("Model card", "https://huggingface.co/amazon/chronos-bolt-small"),
                        ("Paper (arXiv 2403.07815)", "https://arxiv.org/abs/2403.07815"),
                    ],
                    arch="Chronos treats forecasting as language modelling. It scales and "
                         "quantises the series into a fixed token vocabulary, trains a "
                         "T5-style transformer on the token sequences with a cross-entropy "
                         "loss, and forecasts by sampling tokens. This study runs the "
                         "Chronos-Bolt variant (chronos-bolt-small), which patches the "
                         "context and emits quantiles directly in a single forward pass "
                         "rather than sampling autoregressively; it is far faster, but its "
                         "log-likelihood is a quantile reconstruction, so read its CRPS as "
                         "the primary signal."),
    "tirex": dict(name="TiRex", key="TiRex(wide)", tight_key="TiRex", vendor="NX-AI",
                  license="NXAI Community License", arms=True,
                  blurb="TiRex is a 35M-parameter, xLSTM-based zero-shot forecaster that "
                        "emits quantile predictions directly.",
                  note="Loaded from NX-AI/TiRex on CPU. Commercial use is gated above "
                       "&euro;100M revenue; included here under research use with the "
                       "required attribution.",
                  links=[
                      ("GitHub", "https://github.com/NX-AI/tirex"),
                      ("Model card", "https://huggingface.co/NX-AI/TiRex"),
                      ("Paper (arXiv 2505.23719)", "https://arxiv.org/abs/2505.23719"),
                      ("License", "https://huggingface.co/NX-AI/TiRex/blob/main/LICENSE"),
                  ],
                  arch="TiRex is built on the xLSTM recurrent architecture rather than "
                       "attention, at 35M parameters. It ingests the context and emits nine "
                       "quantiles directly in one pass, and is trained for in-context "
                       "zero-shot forecasting across both short and long horizons. Its small "
                       "size is the notable part: it leads public leaderboards while being "
                       "an order of magnitude smaller than the transformer foundation models.",
                  external=[
                      ("GIFT-Eval", "https://huggingface.co/spaces/Salesforce/GIFT-Eval",
                       "Salesforce's general forecasting benchmark: 7 domains, about 98 "
                       "dataset configs, multi-horizon point and quantile accuracy on the "
                       "series levels. TiRex reports at the top of it, a 35M model ahead "
                       "of far larger ones."),
                      ("Chronos-ZS / fev-leaderboard",
                       "https://huggingface.co/spaces/autogluon/fev-leaderboard",
                       "AutoGluon's zero-shot leaderboard over the Chronos evaluation "
                       "datasets, where TiRex also reports strongly."),
                      ("Paper benchmarks (NeurIPS 2025)",
                       "https://arxiv.org/abs/2505.23719",
                       "The authors' own long- and short-horizon evaluation against "
                       "TabPFN-TS, Chronos-Bolt, TimesFM, and Moirai."),
                      ("Third-party analysis",
                       "https://aihorizonforecast.substack.com/p/tirex-lstms-take-the-lead-again-in",
                       "An independent write-up of TiRex's leaderboard results."),
                  ]),
    "timesfm": dict(name="TimesFM", key="TimesFM(wide)", tight_key="TimesFM", vendor="Google", version="2.5",
                    license="Apache-2.0", arms=True,
                    blurb="TimesFM is a decoder-only, patched time-series transformer; "
                          "we score version 2.5.",
                    note="Run zero-shot with a fixed 128-length context.",
                    links=[
                        ("GitHub", "https://github.com/google-research/timesfm"),
                        ("Paper (arXiv 2310.10688)", "https://arxiv.org/abs/2310.10688"),
                    ],
                    arch="TimesFM is a decoder-only transformer in the style of a language "
                         "model. It splits the context into fixed-length patches, treats "
                         "each patch as a token, and is pretrained on a large corpus of real "
                         "and synthetic series. This study scores version 2.5 (200M "
                         "parameters) with its continuous quantile head, which emits the "
                         "predictive spread directly."),
    "timesfm3": dict(name="TimesFM3", key="TimesFM3(wide)", tight_key="TimesFM3", vendor="Google",
                      license="timesfm-non-commercial-license-v1.0", arms=True,
                      blurb="Google's next TimesFM generation; same decoder-only, "
                            "patched-transformer family as 2.5, scored on the identical "
                            "protocol so the two checkpoints are directly comparable.",
                      note="Run zero-shot with a fixed 128-length context, same as 2.5. "
                           "Research/benchmarking use only under the model's license.",
                      links=[
                          ("GitHub", "https://github.com/google-research/timesfm"),
                          ("Model card", "https://huggingface.co/google/timesfm-3.0-pytorch"),
                      ],
                      arch="Same decoder-only, patched-transformer architecture as TimesFM "
                           "2.5. This study scores the 3.0 checkpoint with its native "
                           "quantile head, under the identical protocol (128-length "
                           "context, one-step change series) used for every other model "
                           "here, so a comparison to the 2.5 numbers on the "
                           "<a href=\"/foundation/timesfm.html\">TimesFM page</a> is "
                           "apples-to-apples."),
    "sundial": dict(name="Sundial", key="Sundial", vendor="Tsinghua (THUML)",
                    license="see model card", arms=False,
                    blurb="Sundial is a generative time-series model; we draw samples "
                          "per step and score the empirical predictive.",
                    note="Run raw only in this study; the collaborative arms were built "
                         "for the three strongest models first.",
                    links=[
                        ("GitHub", "https://github.com/thuml/Sundial"),
                        ("Model card", "https://huggingface.co/thuml/sundial-base-128m"),
                        ("Paper (arXiv 2502.00816)", "https://arxiv.org/abs/2502.00816"),
                    ],
                    arch="Sundial is a decoder-only transformer trained without discrete "
                         "tokenisation. It embeds continuous-valued patches and learns a "
                         "generative TimeFlow head by flow-matching, so instead of a "
                         "parametric density it produces samples of plausible futures. This "
                         "study draws those samples (the base-128m model) and scores their "
                         "empirical predictive; it is pretrained on the trillion-point "
                         "TimeBench corpus."),
    "flowstate": dict(name="FlowState", key="flowstate(wide)", tight_key="flowstate", vendor="IBM",
                      license="research checkpoint (arXiv:2508.05287)", arms=False,
                      blurb="FlowState is a state-space time-series model, loaded via "
                            "IBM's granite-tsfm.",
                      note="Research checkpoint (research use only); run raw. The "
                           "collaborative arms were built for the three strongest "
                           "models first.",
                      links=[
                          ("Model card", "https://huggingface.co/ibm-research/flowstate"),
                          ("Paper (arXiv 2508.05287)", "https://arxiv.org/abs/2508.05287"),
                      ],
                      arch="FlowState pairs a state-space model (SSM) encoder with a "
                           "functional-basis decoder. The decoder is continuous in time, "
                           "which makes the model equivariant to the sampling rate and able "
                           "to forecast at any resolution and horizon without retraining; it "
                           "emits quantiles directly. It is an IBM research checkpoint loaded "
                           "through granite-tsfm."),
    "timestral": dict(name="Timestral", key="Timestral-209M(q21)", tight_key="Timestral-209M",
                      recon="native21", vendor="Mistral AI",
                      version="209M", license="code Apache-2.0; weights Modified MIT",
                      arms=False,
                      blurb="Timestral is Mistral's zero-shot time-series model, released "
                            "15 October 2026 in four sizes; it emits 21 non-crossing "
                            "quantiles per step, from the 1st to the 99th percentile.",
                      note="Run zero-shot on CPU with a fixed 128-length context, "
                           "symmetric averaging and the nonnegativity clip switched off "
                           "(the series are signed changes). The headline row is the 209M "
                           "checkpoint scored on all 21 native levels; the other sizes and "
                           "the nine-decile reconstruction are tabled below.",
                      links=[
                          ("GitHub", "https://github.com/mistralai/timestral"),
                          ("Model card", "https://huggingface.co/mistralai/Timestral-28M"),
                      ],
                      arch="Timestral is a patched transformer with an hourglass encoder, "
                           "trained to emit 21 quantile levels per step with a context of "
                           "up to 32,768 points and support for covariates and multiple "
                           "variates, none of which this univariate study uses. Its 1% and "
                           "99% quantiles are native outputs, so its density needs no "
                           "bandwidth inflation to carry tails. Scored on all 21 levels, the "
                           "123M and 209M are ahead of Laplace at the median on weekly, "
                           "monthly and M4-hourly series, level on price, and a few "
                           "hundredths behind on daily econ, with coverage slightly below "
                           "Laplace's (0.87 to 0.90 against 0.89 to 0.92). On the nine deciles alone it reads like every other "
                           "quantile model, about half a nat behind. Pretraining "
                           "contamination is unchecked.",
                      variants=[
                          ("Timestral-5M(q21)", "5M, 21 levels"),
                          ("Timestral-28M(q21)", "28M, 21 levels"),
                          ("Timestral-123M(q21)", "123M, 21 levels"),
                          ("Timestral-209M(q21)", "209M, 21 levels"),
                          ("Timestral-5M", "5M, nine deciles"),
                          ("Timestral-28M", "28M, nine deciles"),
                          ("Timestral-123M", "123M, nine deciles"),
                          ("Timestral-209M", "209M, nine deciles"),
                      ]),
    "t0gamma": dict(name="t0-gamma", key="t0-gamma(q21)", tight_key="t0-gamma",
                    recon="native21", vendor="The Forecasting Company",
                    version="256M", license="Apache-2.0", arms=False,
                    blurb="t0-gamma is The Forecasting Company's third public t0 checkpoint, "
                          "released 13 October 2026: a 256M-parameter decoder-style patch "
                          "transformer that predicts 21 quantile levels natively and ranks "
                          "first among single zero-shot models on fev-bench and TIME.",
                    note="Run zero-shot on CPU with a fixed 128-length context (four 32-point "
                         "patches) through the direct predict path, with the nonnegativity clip, "
                         "integer snapping and sign-flip averaging switched off and no "
                         "cross-series inference. The headline row is all 21 native levels; the "
                         "nine-decile subset and the vendor's sign-flip averaging are tabled "
                         "below.",
                    links=[
                        ("GitHub", "https://github.com/theforecastingcompany/tfc-t0"),
                        ("Model card", "https://huggingface.co/theforecastingcompany/t0-gamma"),
                        ("Paper (arXiv 2609.24559)", "https://arxiv.org/abs/2609.24559"),
                        ("Release post", "https://www.theforecastingcompany.com/blog/t0-gamma/"),
                    ],
                    arch="t0 is a decoder-style patch transformer built for forecasting with "
                         "covariates and multivariate context, with a 32-step patch and a "
                         "1,024-step native horizon; none of the covariate machinery is used "
                         "here. The paper (arXiv 2609.24559) documents the alpha and beta "
                         "checkpoints; gamma's training recipe is described only in the release "
                         "post. On its native 21 levels it is within 0.1 nats of Laplace on "
                         "daily econ, level on price and weekly, and ahead on monthly and "
                         "M4-hourly, with coverage 0.89 to 0.91. The vendor's sign-flip "
                         "averaging adds about 0.01 nats at twice the runtime. Pretraining "
                         "contamination is unchecked.",
                    variants=[
                        ("t0-gamma(q21)", "21 levels"),
                        ("t0-gamma(q21+sym)", "21 levels, sign-flip averaging"),
                        ("t0-gamma", "nine deciles"),
                    ]),
    "timeh2o": dict(name="TimeH2O", key="TimeH2O-v1(wide)", tight_key="TimeH2O-v1", vendor="H2O.ai",
                    version="v1 (108.8M) and v1-tiny (5.8M)", license="H2O Model Non-Commercial Licence v1.0",
                    arms=False,
                    blurb="TimeH2O is H2O.ai's time-series foundation model, released 23 October "
                          "2026 in a 108.8M and a 5.8M size, trained on the nine deciles.",
                    note="Run zero-shot on CPU with a fixed 128-length context through h2ofm's "
                         "forecast_many, with the nonnegativity clip and integer snapping off "
                         "and the package's own patch ensemble and flip-equivariant blend kept. "
                         "The weights are gated and licensed for testing, evaluation and "
                         "research only.",
                    links=[
                        ("Model card", "https://huggingface.co/h2oai/timeh2o-v1"),
                        ("Package (h2ofm)", "https://pypi.org/project/h2ofm/"),
                    ],
                    arch="The architecture is described on the model card. Two sizes are run "
                         "here; the tight arm reconstructs the nine deciles with quantile_dist, "
                         "the original study's reconstruction. Pretraining contamination is "
                         "unchecked.",
                    variants=[
                        ("TimeH2O-v1(wide)", "108.8M, wide"),
                        ("TimeH2O-v1-tiny(wide)", "5.8M, wide"),
                        ("TimeH2O-v1", "108.8M, tight"),
                    ]),
    "chronos2": dict(name="Chronos-2", key="Chronos-2", tight_key="Chronos-2", recon="native21",
                     vendor="Amazon", version="120M", license="Apache-2.0", arms=False,
                     blurb="Chronos-2 is Amazon's encoder-only successor to Chronos-Bolt (arXiv "
                           "2510.15821, October 2025): 120M parameters with group attention and 21 "
                           "native quantile levels.",
                     note="Run zero-shot on CPU with a fixed 128-length context, one series per "
                          "group with no covariates and cross_learning off, so a forecast does "
                          "not depend on the rest of the batch. Its quantile levels are not "
                          "constrained to be monotone; crossings are rearranged by sorting.",
                     links=[
                         ("GitHub", "https://github.com/amazon-science/chronos-forecasting"),
                         ("Model card", "https://huggingface.co/amazon/chronos-2"),
                         ("Report (arXiv 2510.15821)", "https://arxiv.org/abs/2510.15821"),
                     ],
                     arch="Pretraining includes all 414 M4 hourly series, the whole hourly panel "
                          "here, and other M4 frequencies, so its hourly row measures recall as "
                          "well as forecasting. No FRED dataset is named in its training data.",
                     variants=[("Chronos-2", "21 levels")]),
    # density-native models: scored by their own output density at the realised value
    # (arm_adapters.NativeDensity); quantiles and CRPS from 300 draws of the same law
    "lagllama": dict(name="Lag-Llama", key="Lag-Llama(native)", tight_key="Lag-Llama(native)", recon="native-density",
                     vendor="Rasul et al. (ServiceNow, Morgan Stanley, Mila)", version="2.4M", license="Apache-2.0",
                     arms=False,
                     blurb="Lag-Llama is a decoder-only transformer over lagged values (lags up to 1,092 steps) "
                           "with a Student-t output head.",
                     note="Run zero-shot on CPU with a 128-step context and linear RoPE scaling, as its README "
                          "directs for contexts longer than its training length. The checkpoint expects calendar "
                          "features; each window gets a regular calendar at the panel's frequency.",
                     links=[("Model card", "https://huggingface.co/time-series-foundation-models/Lag-Llama"),
                            ("GitHub", "https://github.com/time-series-foundation-models/lag-llama"),
                            ("Paper (arXiv 2310.08278)", "https://arxiv.org/abs/2310.08278")],
                     arch="Decoder-only transformer, Student-t predictive.",
                     variants=[("Lag-Llama(native)", "Student-t density")]),
    "toto1": dict(name="Toto 1.0", key="Toto-Open-Base-1.0(native)", tight_key="Toto-Open-Base-1.0(native)",
                  recon="native-density", vendor="Datadog", version="Open-Base 1.0 (151M)", license="Apache-2.0",
                  arms=False,
                  blurb="Toto 1.0 is Datadog's decoder over 64-step patches with a 24-component Student-t "
                        "mixture head, trained mostly on observability metrics.",
                  note="Run zero-shot on CPU with a 128-step context (two patches) from toto-ts 0.2.0.",
                  links=[("Model card", "https://huggingface.co/Datadog/Toto-Open-Base-1.0"),
                         ("GitHub", "https://github.com/DataDog/toto")],
                  arch="Decoder over patches, Student-t mixture predictive.",
                  variants=[("Toto-Open-Base-1.0(native)", "Student-t mixture density")]),
    "moirai1": dict(name="Moirai 1.x", key="Moirai-MoE-small(native)", tight_key="Moirai-MoE-small(native)",
                    recon="native-density", vendor="Salesforce AI Research", version="small", license="CC BY-NC 4.0",
                    arms=False,
                    blurb="Moirai 1.0 and 1.1 are masked encoders and Moirai-MoE a sparse mixture-of-experts "
                          "decoder; all three emit a mixture of Student-t, normal, negative binomial and "
                          "log-normal components.",
                    note="Run zero-shot on CPU with a 128-step context from uni2ts 2.0.0. Moirai 1.x picks its "
                         "patch size per series by the vendor's auto rule; Moirai-MoE uses patch 16.",
                    links=[("Model card", "https://huggingface.co/Salesforce/moirai-moe-1.0-R-small"),
                           ("GitHub", "https://github.com/SalesforceAIResearch/uni2ts")],
                    arch="Masked encoder (1.x) or MoE decoder, mixture predictive.",
                    variants=[("Moirai-MoE-small(native)", "MoE small"),
                              ("Moirai-1.1-R-small(native)", "1.1-R small"),
                              ("Moirai-1.0-R-small(native)", "1.0-R small")]),
    "chronos3": dict(name="Chronos-3", key="Chronos-3-base(q103)", tight_key="Chronos-3-base(q103)",
                     recon="native103", vendor="Amazon", version="base (473M)", license="Apache-2.0",
                     perf_names=(),   # speed and size not yet measured; no prefix guess
                     arms=False,
                     blurb="Chronos-3 (Amazon, December 2026) is an encoder-only transformer in five "
                           "sizes from 25M to 1.5B parameters, emitting 103 quantile levels from 0.001 "
                           "to 0.999 that are non-crossing by construction.",
                     note="Run zero-shot on CPU with a fixed 128-length context from chronos-forecasting "
                          "3.0.0 at pinned weights revision 82143e8 (base) and 807c039 (small). Univariate "
                          "input with no covariates and no text. cross_learning is off, so a forecast does "
                          "not depend on the rest of the batch. Nonnegativity clipping and integer snapping "
                          "are off, because they would alter a signed change series. The vendor's sign-flip "
                          "averaging and context upsampling are kept.",
                     links=[("GitHub", "https://github.com/amazon-science/chronos-forecasting"),
                            ("Model card", "https://huggingface.co/amazon/chronos-3-base"),
                            ("Training data", "https://huggingface.co/amazon/chronos-3-base/blob/main/TRAINING_DATA.md")],
                     arch="Training data includes the M4 competition series and datasets from GIFT-Eval's "
                          "pretraining set (cutoff 2025-01-15); no FRED dataset is named. The hourly row may "
                          "measure recall as well as forecasting.",
                     variants=[("Chronos-3-base(q103)", "base, 473M, 103 levels"),
                               ("Chronos-3-small(q103)", "small, 156M, 103 levels")]),
    "tirex2": dict(name="TiRex-2", key="TiRex-2(wide)", tight_key="TiRex-2", vendor="NX-AI",
                   version="38.4M (univariate)", license="Apache-2.0", arms=False,
                   blurb="TiRex-2 is NX-AI's successor to TiRex (arXiv 2607.01204, NeurIPS 2026 "
                         "oral), an xLSTM forecaster with a nine-decile head; package 0.5.0 of "
                         "9 November 2026.",
                   note="Run zero-shot on CPU with a fixed 128-length context, with both "
                        "test-time augmentations (sign flip, trend differencing) off.",
                   links=[
                       ("GitHub", "https://github.com/NX-AI/tirex-2"),
                       ("Model card", "https://huggingface.co/NX-AI/TiRex-2"),
                       ("Paper (arXiv 2607.01204)", "https://arxiv.org/abs/2607.01204"),
                   ],
                   arch="Pretrained on the Chronos datasets and LOTSA, which include M4 and the "
                        "Monash archive's fred_md. NX-AI also publishes a GIFT-Eval-"
                        "decontaminated checkpoint, not used here.",
                   tight_text=_fixed_tight("TiRex-2"),
                   variants=[("TiRex-2(wide)", "wide"), ("TiRex-2", "tight")]),
    "toto2": dict(name="Toto 2.0", key="Toto2-2.5B(wide)", tight_key="Toto2-2.5B", vendor="Datadog",
                  version="4M, 22M, 313M, 1B, 2.5B", license="Apache-2.0", arms=False,
                  blurb="Toto 2.0 is Datadog's family of forecasting transformers (arXiv "
                        "2605.20119, May 2026) in five sizes from 4M to 2.5B parameters, with a "
                        "nine-decile head. The headline row is the largest size.",
                  note="Run zero-shot on CPU with a fixed 128-length context through the direct "
                       "forecast path, one variate per series, no covariates, and the GluonTS "
                       "wrapper's quantile cap off.",
                  links=[
                      ("GitHub", "https://github.com/DataDog/toto"),
                      ("Model card", "https://huggingface.co/Datadog/Toto-2.0-2.5B"),
                      ("Paper (arXiv 2605.20119)", "https://arxiv.org/abs/2605.20119"),
                  ],
                  arch="The base checkpoints are trained on Datadog observability metrics and "
                       "synthetic series only, with no public forecasting data, so none of the "
                       "panels here can have been seen in training. The five sizes test the "
                       "paper's claim that accuracy improves with scale.",
                  tight_text=_fixed_tight("Toto2-2.5B"),
                  variants=[(f"Toto2-{s}(wide)", f"{s}, wide") for s in ("4m", "22m", "313m", "1B", "2.5B")]),
    "ttm3": dict(name="TTM-R3", key="TTM-R3(wide)", tight_key="TTM-R3", vendor="IBM Research",
                 version="1.48M (90-30 branch)", license="Apache-2.0", arms=False,
                 blurb="TTM-R3 is IBM's third release of the TinyTimeMixer family (Granite time "
                       "series), small MLP-mixer forecasters with a nine-decile head.",
                 note="TTM checkpoints are tied to a context length and none takes 128, so the "
                      "arm uses the 90-30 branch on the last 90 values of the 128-length "
                      "context. Univariate, no exogenous inputs, no fine-tuning.",
                 links=[
                     ("GitHub", "https://github.com/ibm-granite/granite-tsfm"),
                     ("Model card", "https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3"),
                 ],
                 arch="Trained on selected GIFT-Eval pretraining and training datasets; the list "
                      "is not published, so overlap with the M4 hourly panel cannot be ruled out.",
                 tight_text=_fixed_tight("TTM-R3"),
                 variants=[("TTM-R3(wide)", "wide"), ("TTM-R3", "tight")]),
    "moirai2": dict(name="Moirai 2.0", key="Moirai-2.0-small(wide)", tight_key="Moirai-2.0-small",
                    vendor="Salesforce", version="small (11.4M)", license="CC BY-NC 4.0", arms=False,
                    blurb="Moirai 2.0 is Salesforce's decoder-only successor to Moirai (arXiv "
                          "2511.11698) with a nine-decile head. Only the small size is public.",
                    note="Run zero-shot on CPU with a fixed 128-length context, univariate. Its "
                         "deciles are not constrained to be monotone; crossings are rearranged "
                         "by sorting. The weights are licensed for research use only.",
                    links=[
                        ("GitHub (uni2ts)", "https://github.com/SalesforceAIResearch/uni2ts"),
                        ("Model card", "https://huggingface.co/Salesforce/moirai-2.0-R-small"),
                        ("Paper (arXiv 2511.11698)", "https://arxiv.org/abs/2511.11698"),
                    ],
                    arch="Pretraining includes GIFT-Eval's pretraining set, which contains "
                         "fred_md (107 FRED-MD monthly series), and GIFT-Eval's training split, "
                         "which covers every M4 frequency, so its monthly and hourly rows "
                         "measure recall as well as forecasting.",
                    tight_text=_fixed_tight("Moirai-2.0-small"),
                    variants=[("Moirai-2.0-small(wide)", "wide"), ("Moirai-2.0-small", "tight")]),
    "tinycast": dict(name="TinyCast", key="TinyCast(wide)", tight_key="TinyCast", vendor="RAWS Labs",
                     version="146,505 parameters", license="Apache-2.0", arms=False,
                     blurb="TinyCast is a 146,505-parameter attention-free forecaster with a "
                           "periodogram phase prior and a nine-decile head (arXiv 2608.15767, "
                           "August 2026).",
                     note="Run zero-shot on CPU with a fixed 128-length context, which the "
                          "package left-pads to its 2048-step input with the first value; no "
                          "downsampling, no frequency hint, sign-flip averaging off in the "
                          "headline arm and on in TinyCast(flip), the setting behind its "
                          "published GIFT-Eval numbers.",
                     links=[
                         ("GitHub", "https://github.com/raws-labs/tinycast"),
                         ("Model card", "https://huggingface.co/raws-labs/tinycast"),
                         ("Paper (arXiv 2608.15767)", "https://arxiv.org/abs/2608.15767"),
                     ],
                     arch="An attention-free model: a dilated causal convolution encoder, a "
                          "periodogram phase prior with no parameters, and a nine-decile decoder "
                          "rolled out in 48-step blocks. Trained on GIFT-Eval's pretraining set, "
                          "with the datasets overlapping the GIFT-Eval and Chronos zero-shot test "
                          "sets removed (the exclusion list is not published), plus Chronos "
                          "KernelSynth and synthetic series.",
                     tight_text=_fixed_tight("TinyCast"),
                     variants=[("TinyCast(wide)", "wide"), ("TinyCast", "tight"),
                               ("TinyCast(flip)", "tight, sign-flip averaging")]),
    # #355 batch (November 2026)
    "simons": dict(name="Simons", key="Simons-297M(wide)", tight_key="Simons-297M", vendor="Abel AI Lab",
                   version="25M, 60M, 178M and 297M", license="Apache-2.0 code; OpenMDW-1.1 weights", arms=False,
                   blurb="Simons is Abel AI Lab's family of nine-decile forecasters (Hugging Face repos "
                         "29 October 2026, code released 11 November 2026 as simons 0.1.0), in four sizes "
                         "from 25M to 297M parameters.",
                   note="Run zero-shot on CPU with a fixed 128-length context, which the package left-pads "
                        "to its own window. Pretrained on abel-lab/Simons-Pretrain, synthetic series plus "
                        "real data; the published list has no FRED, FRED-MD or M4, and carries Monash "
                        "copies. Its config (7 December 2026) states a knowledge cutoff of October 2026, "
                        "August 2026 for economics, finance and sales, so training data can overlap the "
                        "last months of the weekly and daily test windows. The four sizes score close "
                        "together; the largest gap is on M4-hourly, where the 25M trails the other three "
                        "by about 0.05 nats.",
                   links=[
                        ("Model card (297M)", "https://huggingface.co/abel-lab/Simons-297M"),
                        ("Code", "https://github.com/Abel-ai-lab/Simons"),
                        ("Pretraining data", "https://huggingface.co/datasets/abel-lab/Simons-Pretrain"),
                   ],
                   arch="Nine native deciles; context 16,384 (25M, 60M) or 32,768 (178M, 297M). The tight "
                        "arm reconstructs the deciles with quantile_dist, the original study's "
                        "reconstruction.",
                   variants=[
                        ("Simons-297M(wide)", "297M, wide"),
                        ("Simons-178M(wide)", "178M, wide"),
                        ("Simons-60M(wide)", "60M, wide"),
                        ("Simons-25M(wide)", "25M, wide"),
                        ("Simons-297M", "297M, tight"),
                   ]),
    "ciproto": dict(name="ci-proto", key="ci-proto(wide)", tight_key="ci-proto", vendor="Continuous Intelligence",
                    version="167M", license="ci-proto Code and Model Licence v1.0", arms=False,
                    blurb="ci-proto is Continuous Intelligence's nine-decile forecaster (code and weights "
                          "released 11 November 2026): 167M parameters adapted from TiRex-2 and xLSTM.",
                    note="Run zero-shot on CPU with a fixed 128-length context through the "
                         "continuousintelligence package at a pinned weights revision. The licence is "
                         "Apache-2.0 plus a public attribution notice and a one-time e-mail to the vendor "
                         "when a product, service or model using its code, weights or outputs is "
                         "distributed. Training data is undisclosed beyond 'a large corpus of real-world "
                         "and synthetic time series'; its fev-bench submission declares no fev-bench data.",
                    links=[
                        ("Model card", "https://huggingface.co/ContinuousIntelligence/ci-proto"),
                        ("Code", "https://github.com/continuousintelligence/ci"),
                    ],
                    arch="Nine native deciles from a patch model with Mamba-3 blocks and multivariate "
                         "attention, with components adapted from TiRex-2 and xLSTM. The tight arm "
                         "reconstructs the deciles with quantile_dist, the original study's reconstruction.",
                    variants=[
                        ("ci-proto(wide)", "167M, wide"),
                        ("ci-proto", "167M, tight"),
                    ]),
    "hirondel": dict(name="Hirondel-7M", key="Hirondel-7M(wide)", tight_key="Hirondel-7M", vendor="Tncrd",
                     version="7.5M (v1.1.0)", license="Apache-2.0", arms=False,
                     blurb="Hirondel-7M is a 7.5M-parameter nine-decile forecaster by a single anonymous "
                           "author (Hugging Face repo 23 October 2026, code v1.1.0 on 2 November 2026): a "
                           "patch-16 looped stack of delta-rule blocks.",
                     note="Run zero-shot on CPU with a fixed 128-length context from the hirondel package at "
                          "tag v1.1.0 and a pinned weights revision. Its DATA.md lists 56 real sources plus "
                          "about half synthetic windows; ERA5 reached it through GiftEvalPretrain. Its "
                          "coarse long-history window is inactive at this context.",
                     links=[
                        ("Model card", "https://huggingface.co/Tncrd/Hirondel-7M"),
                        ("Code", "https://github.com/tncrd/hirondel"),
                     ],
                     arch="Nine native deciles, monotone by construction. The tight arm reconstructs them "
                          "with quantile_dist, the original study's reconstruction.",
                     variants=[
                        ("Hirondel-7M(wide)", "7.5M, wide"),
                        ("Hirondel-7M", "7.5M, tight"),
                     ]),
    "iamtime": dict(name="iAmTime", key="iAmTime-base", tight_key="iAmTime-base", recon="native21",
                    vendor="Anish Saha", version="base (302M)", license="Apache-2.0", arms=False,
                    blurb="iAmTime (arXiv 2603.22586, March 2026; weights 25 September 2026) is a T5-style "
                          "encoder-decoder of 302M parameters that emits 21 native quantile levels.",
                    note="Run zero-shot on CPU with a fixed 128-length context from the iamtime package at a "
                         "pinned commit, scored on its own 21 levels with no reconstruction choice to make. "
                         "Trained on the Chronos pretraining corpus (which includes M4 Monthly and several "
                         "Monash sets) plus 2.5M series from a listed subset of GiftEvalPretrain; no FRED or "
                         "FRED-MD in its training lists.",
                    links=[
                        ("Model card", "https://huggingface.co/anishsaha/iAmTime-base-forecast"),
                        ("Paper", "https://arxiv.org/abs/2603.22586"),
                        ("Code", "https://github.com/anishsaha12/iAmTime"),
                    ],
                    arch="12+12 layer encoder-decoder, d_model 768, 21 native quantile levels. M4 Monthly "
                         "is in its pretraining corpus, so its monthly row is not a clean zero-shot read.",
                    variants=[
                        ("iAmTime-base", "302M, 21 native levels"),
                    ]),
    "timessm": dict(name="TimeSSM", key="TimeSSM-2.5M(wide)", tight_key="TimeSSM-2.5M", vendor="Yvann Vincent",
                    version="2.5M", license="Apache-2.0", arms=False,
                    blurb="TimeSSM-2.5M (weights 11 October 2026) is an independent 2.5M-parameter state-space "
                          "forecaster: six gated S4D blocks emitting quantiles through cumulative softplus "
                          "widths.",
                    note="Run zero-shot on CPU with a fixed 128-length context from the TimeSSM package at a "
                         "pinned commit and weights revision. It loses to laplace on every stratum: by 0.4 to "
                         "1.1 nats under the wide reconstruction and by 1.7 to 4.1 under the tight one. It is "
                         "listed for completeness.",
                    links=[
                        ("Model card", "https://huggingface.co/IUseAMouse/timessm-2.5m"),
                        ("Code", "https://github.com/IUseAMouse/TimeSSM"),
                    ],
                    arch="Six gated S4D blocks with complex diagonal state, quantile head with monotone "
                         "widths. The tight arm reconstructs the deciles with quantile_dist.",
                    variants=[
                        ("TimeSSM-2.5M(wide)", "2.5M, wide"),
                        ("TimeSSM-2.5M", "2.5M, tight"),
                    ]),
    # November 2026 additions (GIFT-Eval scan and foundationalprediction #4, #5)
    "patchtstfm": dict(name="PatchTST-FM", key="PatchTST-FM-r2(q99)", tight_key="PatchTST-FM-r2(q99)",
                       recon="native99", vendor="IBM Research", version="r2 (~385M)", license="OpenMDW-1.0",
                       arms=False,
                       blurb="Granite PatchTST-FM r2 (weights 7 August 2026) is a patch transformer that emits "
                             "99 quantile levels. On GIFT-Eval it is the best open-weight entry (CRPS 0.467 "
                             "relative to seasonal naive).",
                       note="Run zero-shot on CPU with a fixed 128-length context from granite-tsfm 0.3.12 at "
                            "pinned weights revision b125275. Pretraining: a GiftEvalPretrain subset, "
                            "KernelSynth, TSMixup outside GIFT-Eval's evaluation set, and CauKer; FRED and "
                            "M4 are not named.",
                       links=[
                          ("Model card", "https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r2"),
                          ("Code", "https://github.com/ibm-granite/granite-tsfm"),
                       ],
                       arch="Patch transformer with conformer blocks, 99 native quantile levels.",
                       variants=[("PatchTST-FM-r2(q99)", "r2, 99 native levels")]),
    "tafsut": dict(name="Tafsut", key="Tafsut-base(wide)", tight_key="Tafsut-base",
                   vendor="Huawei GTS and EURECOM", version="univariate base (105M)", license="MIT", arms=False,
                   blurb="Tafsut univariate-base (weights 12 August 2026) is a 105M-parameter forecaster "
                         "trained on about 40M synthetic series and then about 30M real series.",
                   note="Run zero-shot on CPU with a fixed 128-length context from the tafsut package 0.1.0 "
                        "at pinned weights revision a17c92c. The card says series overlapping the evaluation "
                        "benchmarks were excluded; its real data come from GiftEvalPretrain and the Chronos "
                        "corpus, and FRED and M4 are not named.",
                   links=[("Model card", "https://huggingface.co/Tafsut-FM/tafsut-legacy")],
                   arch="Nine native deciles. The tight arm reconstructs them with quantile_dist.",
                   variants=[("Tafsut-base(wide)", "base, wide"), ("Tafsut-base", "base, tight")]),
    "tabby": dict(name="Tabby", key="Tabby-Pretrain(q99)", tight_key="Tabby-Pretrain(q99)", recon="native99",
                  vendor="Huawei Paris Noah's Ark Lab", version="Pretrain (~146M)", license="CC BY-NC 4.0",
                  arms=False,
                  blurb="Tabby-Pretrain (report 12 September 2026) is an encoder-only patch transformer with "
                        "an 8,192-position window and 99 monotone quantile levels. The prompt-tuned Tabby is "
                        "a separate model and is not scored here.",
                  note="Run zero-shot on CPU in float32 with a fixed 128-length context through the official "
                       "predictor (trustworthyAI commit 8675af0) at pinned weights revision b26c277. Weights "
                       "are non-commercial.",
                  links=[("Model card", "https://huggingface.co/paris-noah/Tabby-Pretrain"),
                         ("Paper", "https://arxiv.org/abs/2609.13956"),
                         ("Code", "https://github.com/huawei-noah/trustworthyAI/tree/master/TabbyTSFM")],
                  arch="Encoder-only patch transformer, 99 native quantile levels.",
                  variants=[("Tabby-Pretrain(q99)", "Pretrain, 99 native levels")]),
    "yug": dict(name="Yug", key="Yug(wide)", tight_key="Yug", vendor="Birla AI Labs", version="0.1.2 (271.8M)",
                license="CC BY-NC 4.0", arms=False,
                blurb="Yug (October 2026) is a 271.8M-parameter forecaster that returns nine quantiles "
                      "estimated from sampled trajectories.",
                note="Run zero-shot on CPU with a fixed 128-length context from the yug package 0.1.2 at "
                     "pinned weights revision ec53758, with 100 sampled trajectories and seed 0. Its "
                     "frequency argument selects a learned embedding and is set from the corpus. Code is "
                     "Apache-2.0; weights are non-commercial.",
                links=[("Model card", "https://huggingface.co/birlaailabs/yug"),
                       ("Code", "https://github.com/birla-ai-labs/yug")],
                arch="Nine quantiles estimated from 100 sampled trajectories; the tight arm reconstructs "
                     "them with quantile_dist.",
                variants=[("Yug(wide)", "wide"), ("Yug", "tight")]),
    "citras": dict(name="CITRAS-FM", key="CITRAS-FM(wide)", tight_key="CITRAS-FM", vendor="Hitachi",
                   version="7M", license="CC BY-NC-SA 4.0", arms=False,
                   blurb="CITRAS-FM (EUSIPCO 2026) is a 7M-parameter covariate-informed forecaster with nine "
                         "quantile outputs, run here on the target alone.",
                   note="Run zero-shot on CPU with a fixed 128-length context from the citras-fm code at "
                        "commit a7f5648 (not on PyPI) and pinned weights revision 8633940, one call per "
                        "context window. Weights are non-commercial.",
                   links=[("Model card", "https://huggingface.co/hitachi-nlp/citras-fm"),
                          ("Paper", "https://arxiv.org/abs/2606.10798"),
                          ("Code", "https://github.com/hitachi-ais/citras-fm")],
                   arch="Nine native deciles. The tight arm reconstructs them with quantile_dist.",
                   variants=[("CITRAS-FM(wide)", "7M, wide"), ("CITRAS-FM", "7M, tight")]),
    "tsicl": dict(name="TS-ICL", key="TS-ICL(q99)", tight_key="TS-ICL", recon="native99", vendor="EDF",
                  version="tsicl-v1", license="Non-commercial", arms=False,
                  blurb="TS-ICL (EDF, June 2026) is an in-context forecaster trained to emit 99 quantile "
                        "levels.",
                  note="Run zero-shot on CPU with a fixed 128-length context from the tsicl package at pinned "
                       "weights revision 19c9403. Its public quantile-level check cannot represent some "
                       "levels (0.07), so the adapter takes every trained level; its quantiles can cross, "
                       "so they are sorted before scoring.",
                  links=[("Model card", "https://huggingface.co/taharnbl/TS-ICL")],
                  arch="99 trained quantile levels, monotone after sorting.",
                  variants=[("TS-ICL(q99)", "99 native levels"), ("TS-ICL(wide)", "nine deciles, wide"),
                            ("TS-ICL", "nine deciles, tight")]),
    "kairos": dict(name="Kairos", key="Kairos-50m(wide)", tight_key="Kairos-50m", vendor="MLDI Lab",
                   version="50M", license="Apache-2.0", arms=False,
                   blurb="Kairos (September 2025) is a parameter-efficient forecaster with a multi-patch "
                         "decoder, trained on the PreSTS corpus of about 300 billion points.",
                   note="Run zero-shot on CPU with a fixed 128-length context from the Kairos code at commit "
                        "16eb4b9 and pinned weights revision b788434. Vendor defaults are kept (averaging "
                        "with the flipped input) except preserve_positivity, which would truncate a signed "
                        "change series and is off.",
                   links=[("Model card", "https://huggingface.co/mldi-lab/Kairos_50m"),
                          ("Code", "https://github.com/foundation-model-research/Kairos")],
                   arch="Nine native deciles. The tight arm reconstructs them with quantile_dist.",
                   variants=[("Kairos-50m(wide)", "50M, wide"), ("Kairos-50m", "50M, tight")]),
    "timers1": dict(name="Timer-S1", key="Timer-S1(wide)", tight_key="Timer-S1(wide)",
                    vendor="Tsinghua (THUML) and ByteDance", version="8.3B MoE (0.75B active)",
                    license="Apache-2.0", arms=False,
                    blurb="Timer-S1 (April 2026) is a mixture-of-experts sibling of Sundial and Timer-XL, "
                          "8.3B parameters in total with 0.75B active, emitting nine quantiles.",
                    note="Run zero-shot on CPU in bfloat16 with a fixed 128-length context through "
                         "transformers 4.57 at pinned weights revision 8911430. Only the generous "
                         "reconstruction is run, to save CPU time. Pretraining includes UTSD, LOTSA, "
                         "GiftEvalPretrain and the Chronos corpus.",
                    links=[("Model card", "https://huggingface.co/bytedance-research/Timer-S1")],
                    arch="Mixture-of-experts decoder, nine native deciles.",
                    variants=[("Timer-S1(wide)", "wide")]),
    "kumo": dict(name="Kumo Tabular", key="Kumo-large-reg(q99)", tight_key="Kumo-large-reg(q99)",
                 recon="native99", vendor="NVIDIA", version="large (215M)", license="OpenMDW-1.1", arms=False,
                 blurb="Kumo Tabular (September 2026) is a tabular in-context model, not a forecaster. "
                       "It is scored here by arranging each context window as a table of lagged changes, "
                       "and its regressor returns 999 quantiles per row.",
                 note="Run zero-shot on CPU through structured-data-models 0.2.1 with the weights at "
                      "commit 3c3e10b (tagged v1.0.1 when downloaded; the tag has since moved). The 128-change context becomes a table of eight lags, "
                      "refreshed every ten test steps, with four ensemble members. The classifier arms "
                      "repeat the TabFM decile-bin protocol. The Apple GPU path returned a different "
                      "median on the same block and is not used.",
                 links=[("Model card", "https://huggingface.co/nvidia/Kumo-Tabular")],
                 arch="Tabular in-context transformer. The regressor emits 999 quantiles; the headline arm "
                      "takes every percentile from 1% to 99%.",
                 variants=[("Kumo-large-reg(q99)", "large, 99 levels"),
                           ("Kumo-large-reg(q21)", "large, 21 levels"),
                           ("Kumo-large-clf8", "large, decile-bin classifier"),
                           ("Kumo-small-reg(q99)", "small (28M), 99 levels"),
                           ("Kumo-small-reg(q21)", "small (28M), 21 levels"),
                           ("Kumo-small-clf8", "small (28M), decile-bin classifier")]),
    "chakrats": dict(name="ChakraTS-OS", key="ChakraTS-OS-10M(q21)", tight_key="ChakraTS-OS-10M",
                     recon="native21", vendor="YHat Labs", version="10M (10.6M parameters)",
                     license="Chakra Non-Commercial 1.0", arms=False,
                     blurb="ChakraTS-OS (YHat Labs, November 2026) is a 10.6M-parameter decoder-only "
                           "transformer over patches of 16 steps, emitting 21 quantile levels.",
                     note="Run zero-shot on CPU with a fixed 128-length context from the yhatmodels 0.1.1 "
                          "package at pinned weights revision a3e12f0, with the vendor's defaults (the "
                          "multi-patch \"pro\" preset and sign-flip averaging). The nonnegativity clip and "
                          "integer snapping are off, because they would alter a signed change series. "
                          "The adapter came from YHat Labs (skaters PR #418). Training data per the model "
                          "card: synthetic series and public real-world time series.",
                     links=[("Model card", "https://huggingface.co/yhatlabs/ChakraTS-OS-10M"),
                            ("Package", "https://github.com/yhatlabs/yhatmodels")],
                     arch="Decoder-only transformer over 16-step patches, 21 native quantile levels.",
                     variants=[("ChakraTS-OS-10M(q21)", "21 native levels"),
                               ("ChakraTS-OS-10M", "nine deciles, tight")]),
}

# NAV comes from docs/sweep_nav.py, the single source of truth. This file used
# to hold its own copy and rewrite only the inner <nav>, which is how the site
# ended up serving three different menus simultaneously.
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, "docs"))
from sweep_nav import NAV                      # noqa: E402


def load_vs():
    out = {}
    with open(os.path.join(BENCH, "canonical_summary_vs_laplace.csv")) as fh:
        for r in csv.DictReader(fh):
            out[(r["study"], r["model"])] = r
    return out


def load_cov():
    out = {}
    with open(os.path.join(BENCH, "canonical_summary_coverage.csv")) as fh:
        for r in csv.DictReader(fh):
            out[(r["study"], r["method"])] = r
    return out


def sweep_nav():
    pages = []
    for root, _dirs, files in os.walk(DOCS):
        for f in files:
            if f.endswith(".html"):
                pages.append(os.path.join(root, f))
    n = 0
    for p in pages:
        src = open(p).read()
        new, k = re.subn(r"      <nav>.*?</nav>", NAV, src, count=1, flags=re.S)
        if k and new != src:
            open(p, "w").write(new)
            n += 1
    print(f"[nav] rewrote {n} of {len(pages)} pages")


# --------------------------------------------------------------- radar / star plot
def _m4_blocks():
    """(soft, hard) series-id sets: first 180 of the M4-hourly corpus vs the rest,
    the same soft/hard split the challenges radar uses."""
    order = []
    p = os.path.join(PREDS, "_corpus_m4-hourly.jsonl")
    if os.path.exists(p):
        with open(p) as fh:
            for line in fh:
                order.append(json.loads(line)["sid"])
    return set(order[:180]), set(order[180:])


def _smean(a, col):
    a = np.asarray(a, float)
    if col == "logpdf":
        a = np.maximum(a, -20.0)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _ratio(store, study, subset, method, col, higher_wins):
    """(wins + 0.5*ties)/n / 0.5 vs laplace on the given metric, the same ratio the
    challenges radar plots: 1.0 = an even split with Laplace, 2.0 = always better,
    0 = always worse. None below 30 shared series."""
    wins = ties = n = 0
    for s in subset:
        km, kb = (study, s, method), (study, s, "laplace")
        if km not in store or kb not in store:
            continue
        a, b = _smean(store[km][col], col), _smean(store[kb][col], col)
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        n += 1
        if a == b:
            ties += 1
        elif (a > b) == higher_wins:
            wins += 1
    return (round((wins + 0.5 * ties) / n / 0.5, 3), n) if n >= 30 else (None, n)


def compute_radar_from_per_series(path, methods):
    """The same per-method radar as compute_radar, read from the summarizer's
    canonical_per_series.csv (study, series, model, verdict, dLL, crps_ratio,
    ...) instead of the full preds store. dLL > 0 is a log-score win over
    laplace, crps_ratio < 1 a CRPS win; equality is a tie, as in _ratio. Loads
    only the rows of ``methods``, so it needs megabytes where load_all needs
    the whole store in memory."""
    soft, hard = _m4_blocks()
    rows = collections.defaultdict(dict)          # (study, method) -> {series: (dLL, crps_ratio)}
    want = set(methods)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["model"] not in want:
                continue
            try:
                rows[(r["study"], r["model"])][r["series"]] = (float(r["dLL"]), float(r["crps_ratio"]))
            except ValueError:
                continue
    def ratio(study, subset, method, idx, higher_wins):
        d = rows.get((study, method), {})
        wins = ties = n = 0
        for s in subset:
            if s not in d:
                continue
            v = d[s][idx]
            ref = 0.0 if idx == 0 else 1.0
            if not np.isfinite(v):
                continue
            n += 1
            if v == ref:
                ties += 1
            elif (v > ref) == higher_wins:
                wins += 1
        return (round((wins + 0.5 * ties) / n / 0.5, 3), n) if n >= 30 else (None, n)
    out = {}
    for method in want:
        ll, crps, ns = [], [], []
        for _label, study, block in RADAR_AXES:
            subset = set(rows.get((study, method), {}))
            if block == "soft":
                subset = subset & soft
            elif block == "hard":
                subset = subset & hard
            l, n = ratio(study, subset, method, 0, True)
            c, _ = ratio(study, subset, method, 1, False)
            ll.append(l); crps.append(c); ns.append(n)
        if any(v is not None for v in ll + crps):
            out[method] = {"ll": ll, "crps": crps, "n": ns}
    return out


def compute_radar(store):
    """Per method -> {'ll':[6], 'crps':[6], 'n':[6]} over the six regime axes."""
    soft, hard = _m4_blocks()
    per_study = collections.defaultdict(set)
    for (st, s, m) in store:
        if m == "laplace":
            per_study[st].add(s)
    methods = {m for (_, _, m) in store} - {"laplace"}
    out = {}
    for method in methods:
        ll, crps, ns = [], [], []
        for _label, study, block in RADAR_AXES:
            subset = per_study.get(study, set())
            if block == "soft":
                subset = subset & soft
            elif block == "hard":
                subset = subset & hard
            l, n = _ratio(store, study, subset, method, "logpdf", True)
            c, _ = _ratio(store, study, subset, method, "crps", False)
            ll.append(l); crps.append(c); ns.append(n)
        if any(v is not None for v in ll + crps):
            out[method] = {"ll": ll, "crps": crps, "n": ns}
    return out


def radar_svg(model, radar):
    """One six-axis regime star plot: the raw model standalone vs Laplace, on the
    log-likelihood win rate (Laplace = the dashed 1.0 ring, outward beats Laplace
    more often). Standalone only; no sandwich arms."""
    W, H, cx, cy, R = 560, 470, 280, 240, 180
    K = len(RADAR_AXES)
    MAXV = 1.5
    color = "#4a3aff"

    def ang(i):
        return -math.pi / 2 + i * 2 * math.pi / K

    def pt(i, v):
        r = R * min(max(v, 0.0), MAXV) / MAXV
        return cx + r * math.cos(ang(i)), cy + r * math.sin(ang(i))

    parts = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:560px;height:auto;'
             f'display:block;margin:0 auto" role="img" '
             f'aria-label="Star plot of {model["name"]} standalone versus Laplace across '
             f'six regime axes; the log-likelihood win rate, Laplace on the 1.0 ring.">']
    for rv in (0.5, 1.0, 1.5):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, rv) for i in range(K)))
        if abs(rv - 1.0) < 1e-9:
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#1a8c4a" '
                         f'stroke-dasharray="5 4" stroke-width="1.5" opacity=".75"/>')
        else:
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#e2e2e2" '
                         f'stroke-width="1"/>')
    for i, (label, _study, _blk) in enumerate(RADAR_AXES):
        ex, ey = pt(i, MAXV)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{ex:.1f}" y2="{ey:.1f}" '
                     f'stroke="#e2e2e2" stroke-width="1"/>')
        lx, ly = pt(i, 1.15)
        anchor = "middle" if abs(lx - cx) < 14 else ("start" if lx > cx else "end")
        dy = 4 if ly >= cy else 0
        parts.append(f'<text x="{lx:.1f}" y="{ly + dy:.1f}" text-anchor="{anchor}" '
                     f'font-size="13" fill="#5a5a5a">{label}</text>')
    lref_x, lref_y = pt(0, 1.0)
    parts.append(f'<text x="{lref_x + 6:.1f}" y="{lref_y - 5:.1f}" font-size="11" '
                 f'fill="#1a8c4a">Laplace = 1.0</text>')
    layers = [(model["key"], color, "", "")]
    if model.get("tight_key") and model["tight_key"] != model["key"]:
        layers.append((model["tight_key"], "#8a8a9a", ' stroke-dasharray="6 4"', " (tight nine-decile reconstruction)"))
    for key, col, dash, tag in reversed(layers):
        d = radar.get(key)
        pairs = [(i, v) for i, v in enumerate(d["ll"])] if d else []
        pairs = [(i, v) for i, v in pairs if v is not None]
        if not pairs:
            continue
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, v) for i, v in pairs))
        fill = f'fill="{col}" fill-opacity=".16"' if not dash else 'fill="none"'
        parts.append(f'<polygon points="{pts}" {fill} stroke="{col}" stroke-width="2"{dash}/>')
        for i, v in pairs:
            x, y = pt(i, v)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" '
                         f'stroke="#fff" stroke-width="1.5"><title>{RADAR_AXES[i][0]}: '
                         f'{key} log-likelihood win rate {v:.2f} vs Laplace{tag} '
                         f'(n={d["n"][i]})</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------- page builder
def fmt_pct(x):
    return f"{x:.0%}"


def standalone_rows(model, vs, cov, key=None):
    key = key or model["key"]
    rows = []
    for k, _short, long in STRATA:
        r = vs.get((k, key))
        c = cov.get((k, key))
        if not r:
            rows.append(f'<tr><td>{long}</td><td colspan="6" class="muted">not yet '
                        f'scored</td></tr>')
            continue
        n = int(r["n_series"])
        w, d, l = int(r["win"]), int(r["draw"]), int(r["loss"])
        dll = float(r["med_dLL"])
        crps = float(r["med_crps_ratio"])
        rawcov = f'{float(c["cov_central90"]):.2f}' if c else "&ndash;"
        tot = w + d + l or 1
        bar = (f'<span class="wdl"><i class="w" style="width:{w/tot*100:.1f}%"></i>'
               f'<i class="d" style="width:{d/tot*100:.1f}%"></i>'
               f'<i class="l" style="width:{l/tot*100:.1f}%"></i></span>')
        rows.append(
            f'<tr><td>{long}</td><td class="num">{n}</td><td>{bar}</td>'
            f'<td class="num">{dll:+.2f}</td><td class="num">{crps:.3f}</td>'
            f'<td class="num">{rawcov}</td></tr>')
    return "\n".join(rows)

_TABLE_HEAD = """    <table>
      <thead><tr><th>stratum</th><th class="num">n</th><th>win / draw / loss vs Laplace</th>
      <th class="num">med &Delta;LL</th><th class="num">CRPS ratio</th>
      <th class="num">cov&#8320;&#8320;</th></tr></thead>
      <tbody>
"""
_TABLE_TAIL = """      </tbody>
    </table>
    <div class="key">
      <span><i style="background:var(--good)"></i>beats Laplace</span>
      <span><i style="background:#c8c8d4"></i>draw</span>
      <span><i style="background:var(--warn)"></i>loses to Laplace</span>
    </div>
"""
_COLS_NOTE = ("Median per-series &Delta; log-likelihood in nats (negative is worse than "
              "Laplace); CRPS ratio to Laplace (above 1 is worse); central-90% coverage "
              "(0.90 target).")


def standalone_tables(model, vs, cov):
    """The headline table on the arm the page is about, then (for quantile
    models) the tight nine-decile reconstruction, each saying what it is."""
    tight = model.get("tight_key")
    if not tight:
        head = (f"<p>{model['name']} issues sample paths rather than quantiles. The arm "
                f"draws 30 samples per step and scores a kernel density on them. That is "
                f"also a reconstruction, with a bandwidth and a sample count behind it, "
                f"and it has not been rescored under a more generous one as the quantile "
                f"models have, so these numbers are a lower bound on the model.</p>")
        return (head + _TABLE_HEAD + standalone_rows(model, vs, cov) + _TABLE_TAIL
                + f'<p style="font-size:.9rem;color:var(--muted)">{_COLS_NOTE}</p>')
    if model.get("recon") == "native-density":
        fair = (f"<h3>Scored by its own density</h3>"
                f"<p>Arm <code>{model['key']}</code>: the log score is the model's own predictive "
                f"density at the realised value, with no reconstruction. Quantiles, coverage and "
                f"CRPS come from 300 draws of the same distribution.</p>")
        fair_note = "Coverage is that of the model's own predictive, estimated from 300 draws."
    elif model.get("recon") == "native99":
        fair = (f"<h3>On the model's native 99 quantile levels</h3>"
                f"<p>Arm <code>{model['key']}</code>: the model's own 1% to 99% quantiles, every "
                f"percentile, through the fixed-bandwidth reconstruction with no bandwidth "
                f"inflation. The density beyond the 1% and 99% anchors is the Gaussian-mixture "
                f"reconstruction's, not an output of the model. This is the fairest density the "
                f"model can be given here, so it is the headline.</p>")
        fair_note = "Coverage is that of the reconstruction on the model's 99 native levels."
    elif model.get("recon") == "native103":
        fair = (f"<h3>On the model's native 103 quantile levels</h3>"
                f"<p>Arm <code>{model['key']}</code>: the model's own 0.1% to 99.9% quantiles "
                f"through the fixed-bandwidth reconstruction, with no bandwidth inflation. "
                f"The density beyond the 0.1% and 99.9% anchors is the Gaussian-mixture "
                f"reconstruction's, not an output of the model. This is the fairest density "
                f"the model can be given here, so it is the headline.</p>")
        fair_note = "Coverage is that of the reconstruction on the model's 103 native levels."
    elif model.get("recon") == "native21":
        fair = (f"<h3>On the model's native 21 quantile levels</h3>"
                f"<p>Arm <code>{model['key']}</code>: the model's own 1% to 99% quantiles "
                f"through the fixed-bandwidth reconstruction, with no bandwidth inflation. "
                f"The outer 1% and 99% anchors are the model's; the density beyond them is "
                f"the Gaussian-mixture reconstruction's, not an output of the model. This is "
                f"the fairest density the model can be given here, so it is the headline.</p>")
        fair_note = ("Coverage is that of the reconstruction on the native 21 levels; fed "
                     "a calibrated normal's quantiles it covers about 0.89, so a perfectly "
                     "calibrated model reads 0.89 here.")
    else:
        fair = (f"<h3>Generous reconstruction</h3>"
                f"<p>Arm <code>{model['key']}</code>: the same nine-decile forecasts, "
                f"reconstructed at three times the local bandwidth "
                f"(<code>nozzles.nozzle_wide</code>), the most generous of the "
                f"reconstructions tested in the <a href=\"/papers.html\">benchmark "
                f"paper</a>. The paper found that the tight reconstruction produces most "
                f"of the half-nat gap, so this arm is the headline.</p>")
        fair_note = ("Coverage is that of the wide reconstruction; fed a calibrated "
                     "normal's deciles it covers about 0.88, so a perfectly calibrated "
                     "model reads 0.88 here.")
    if tight == model["key"]:                 # one arm only (Chronos-2 on its native levels)
        return (fair + _TABLE_HEAD + standalone_rows(model, vs, cov, model["key"]) + _TABLE_TAIL
                + f'<p style="font-size:.9rem;color:var(--muted)">{_COLS_NOTE} {fair_note}</p>')
    tight_block = model.get("tight_text") or (
                   f"<h3>Tight nine-decile reconstruction</h3>"
                   f"<p>Arm <code>{tight}</code>: the same forecasts through "
                   f"<code>quantile_dist</code>, the reconstruction the original study used. "
                   f"Fed the exact deciles of a standard normal it covers 0.81, so a "
                   f"perfectly calibrated model reads 0.81 in this coverage column and "
                   f"pays for it in log score. It understates the model and is kept here "
                   f"for comparison with the earlier numbers.</p>")
    return (fair + _TABLE_HEAD + standalone_rows(model, vs, cov, model["key"]) + _TABLE_TAIL
            + f'<p style="font-size:.9rem;color:var(--muted)">{_COLS_NOTE} {fair_note}</p>'
            + tight_block + _TABLE_HEAD + standalone_rows(model, vs, cov, tight) + _TABLE_TAIL
            + f'<p style="font-size:.9rem;color:var(--muted)">{_COLS_NOTE}</p>')


SANDWICH_ARMS = [
    ("+lap", "vincentize with Laplace"),
    ("~lap", "model location, Laplace residual scale"),
    ("@lap", "Laplace on the model's normal scores"),
    ("&amp;lap", "online portfolio with Laplace"),
]


def _wdl_cell(r):
    if not r:
        return '<td class="num">&ndash;</td><td class="num">&ndash;</td>'
    n = int(r["n_series"]) or 1
    return (f'<td class="num">{float(r["med_dLL"]):+.3f}</td>'
            f'<td class="num">{fmt_pct(int(r["loss"]) / n)}</td>')


def combined_section(model, vs, cov):
    base = model["key"]
    have = any(vs.get((k, base + a.replace("&amp;", "&"))) for k, _s, _l in STRATA for a, _ in SANDWICH_ARMS)
    if not have:
        return (f'<h2>Collaborative use</h2>\n<p>The sandwich arms (<code>+lap</code>, '
                f'<code>~lap</code>, <code>@lap</code>, <code>&amp;lap</code>) have not been run on '
                f'{model["name"]}. The sidecar wraps any per-step predictive, so they can be added '
                f'without retraining. See the <a href="/sidecar.html">sidecar pattern</a>.</p>')
    rows, crows = [], []
    for k, _short, long in STRATA:
        raw = vs.get((k, base))
        if not raw:
            continue
        cells = _wdl_cell(raw)
        for a, _ in SANDWICH_ARMS:
            cells += _wdl_cell(vs.get((k, base + a.replace("&amp;", "&"))))
        rows.append(f'<tr><td>{long}</td>{cells}</tr>')
        cr, ca, cp, cl = (cov.get((k, base)), cov.get((k, base + "@lap")),
                          cov.get((k, base + "&lap")), cov.get((k, "laplace")))
        f = lambda c: f'{float(c["cov_central90"]):.3f}' if c else "&ndash;"
        crows.append(f'<tr><td>{long}</td><td class="num">{f(cr)}</td><td class="num">{f(ca)}</td>'
                     f'<td class="num">{f(cp)}</td><td class="num">{f(cl)}</td></tr>')
    heads = "".join(f'<th class="num" colspan="2">{a}</th>' for a, _ in SANDWICH_ARMS)
    sub = "".join('<th class="num">&Delta;LL</th><th class="num">loss</th>' for _ in range(1 + len(SANDWICH_ARMS)))
    legend = "".join(f'<li><code>{a}</code>: {d}.</li>' for a, d in SANDWICH_ARMS)
    return f"""<h2>Collaborative use</h2>
    <p>Four sandwich arms wrap {model['name']}'s own predictive on this same base
      (<code>{base}</code>), each paired with the standalone run on identical series and windows.
      Each cell gives the median per-series &Delta; log-likelihood against Laplace in nats
      (positive means better than Laplace) and the fraction of series where the arm loses to
      Laplace by the <a href="/draws.html">Diebold&ndash;Mariano test</a>.</p>
    <ul>
      {legend}
    </ul>
    <table>
      <thead><tr><th rowspan="2">stratum</th><th class="num" colspan="2">standalone</th>{heads}</tr>
      <tr>{sub}</tr></thead>
      <tbody>
      {chr(10).join(rows)}
      </tbody>
    </table>
    <p>Central-90% coverage (0.90 target) of the standalone model, its <code>@lap</code> and
      <code>&amp;lap</code> wraps, and Laplace on the same windows:</p>
    <table>
      <thead><tr><th>stratum</th><th class="num">standalone</th><th class="num">@lap</th>
      <th class="num">&amp;lap</th><th class="num">laplace</th></tr></thead>
      <tbody>
      {chr(10).join(crows)}
      </tbody>
    </table>
    <p style="font-size:.9rem;color:var(--muted)">The <a href="/sidecar.html#fairbase">sidecar
      page</a> reads these arms across all six fair bases.</p>"""


def variants_section(model, vs, cov):
    """Optional table of sibling arms (other checkpoint sizes, other quantile
    level sets) scored on the same windows: median dLL vs Laplace and the
    reconstruction's central-90% coverage per stratum."""
    variants = model.get("variants")
    if not variants or len(variants) < 2:
        return ""
    head = "".join(f'<th class="num">{short}</th>' for _k, short, _long in STRATA)
    rows = []
    for key, label in variants:
        cells = []
        for k, _short, _long in STRATA:
            r = vs.get((k, key)); c = cov.get((k, key))
            if not r:
                cells.append('<td class="num">&ndash;</td>'); continue
            cv = f' <span class="muted">({float(c["cov_central90"]):.2f})</span>' if c else ""
            cells.append(f'<td class="num">{float(r["med_dLL"]):+.2f}{cv}</td>')
        mark = " <strong>&larr; page</strong>" if key == model["key"] else ""
        rows.append(f'<tr><td>{label}{mark}</td>{"".join(cells)}</tr>')
    return f"""<h2>Checkpoints and level sets</h2>
    <p>The same model family scored several ways on the identical windows. Each cell is the
      median per-series &Delta; log-likelihood in nats against Laplace (negative is worse),
      with the reconstructed central-90% coverage in parentheses (0.90 target). Rows differ
      by checkpoint, level set or reconstruction, as each label says: 21-level rows feed the
      model's native 1% to 99% quantiles to the fixed-bandwidth reconstruction, wide rows
      reconstruct nine deciles at three times the local bandwidth, and the remaining
      nine-decile rows use the tighter reconstruction described above.</p>
    <table>
      <thead><tr><th>arm</th>{head}</tr></thead>
      <tbody>
      {chr(10).join(rows)}
      </tbody>
    </table>"""


def links_row(model):
    if not model.get("links"):
        return ""
    items = " &middot; ".join(f'<a href="{u}">{l}</a>' for l, u in model["links"])
    return (f'<p class="muted" style="font-size:.92rem;margin-top:-4px">Resources: '
            f'{items}</p>')


def external_section(model):
    ext = model.get("external")
    if not ext:
        return ""
    items = "\n".join(
        f'<li><a href="{u}">{l}</a> &mdash; {note}</li>' for l, u, note in ext)
    return f"""<h2>Existing benchmarks</h2>
    <p>{model['name']} reports strongly on public forecasting leaderboards, which measure a
      different task than this study. Those rank multi-horizon accuracy on curated dataset
      collections; this study scores one-step-ahead density forecasts on economic
      change-series against Laplace. A model can lead one and trail the other, so the
      results here sit alongside, not against, the leaderboards below.</p>
    <ul>
      {items}
    </ul>"""


def arch_section(model):
    if not model.get("arch"):
        return ""
    return f"""<h2>Architecture and methodology</h2>
    <p>{model['arch']}</p>"""


def build_page(slug, model, vs, cov, radar):
    svg = radar_svg(model, radar)
    ver = f" {model['version']}" if model.get("version") else ""
    vendor = f'{model["vendor"]} &middot; ' if model["vendor"] else ""
    intro = f'{model["blurb"]} {model["note"]}'
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>skaters &mdash; {model['name']} vs Laplace</title>
  <meta name="description" content="A per-stratum workup of {model['name']} against the
    Laplace online ensemble: standalone head-to-head, a star plot of not-worse rates, and
    the collaborative sidecar arms." />
  <link rel="stylesheet" href="../academic.css" />
  <style>
    .wdl {{ display:flex; height:15px; width:180px; border-radius:3px; overflow:hidden;
           border:1px solid var(--border); }}
    .wdl i {{ display:block; height:100%; }}
    .wdl .w {{ background:var(--good); }} .wdl .d {{ background:#c8c8d4; }}
    .wdl .l {{ background:var(--warn); }}
    .key {{ display:flex; flex-wrap:wrap; gap:6px 16px; font-size:.85rem;
           color:var(--muted); margin:8px 0 0; justify-content:center; }}
    .key i {{ display:inline-block; width:12px; height:12px; border-radius:2px;
             vertical-align:middle; margin-right:5px; }}
    .muted {{ color:var(--muted); }}
    .meta-row {{ display:flex; flex-wrap:wrap; gap:6px 10px; margin:2px 0 14px; }}
    .meta-row .tag {{ background:#ece9ff; color:var(--accent-dark); border-radius:3px;
                     padding:2px 9px; font-size:.8rem; }}
  </style>
</head>
<body>
  <header class="site-header">
    <div class="nav-inner">
      <a class="brand" href="/">skaters</a>
{NAV}
    </div>
  </header>

  <main>
    <h1>{model['name']} vs Laplace</h1>
    <div class="meta-row">
      <span class="tag">{vendor}{model['name']}{ver}</span>
      <span class="tag">{model['license']}</span>
      <span class="tag">zero-shot</span>
      <span class="tag">one-step change series</span>
    </div>
    <p>{intro}</p>
    {links_row(model)}
    <p>This page measures one thing: how sharp and how well calibrated {model['name']}'s
      univariate predictive density is, one step ahead on a change series, scored against
      Laplace on identical windows. It leaves out the covariates, the multivariate inputs,
      the long horizons and the native quantile or path outputs the model was built for, and
      its log score passes through a reconstruction of the model's quantiles (the table note
      says which). A model can trail here and be the better tool for its own job.</p>
    <p><span class="snapshot" style="background:#ece9ff;color:var(--accent-dark);
      border-radius:4px;padding:2px 9px;font-size:.8rem;font-weight:600">Live snapshot</span>
      &nbsp;Derived from the week-long round-robin study; counts grow as coverage deepens.
      Everything scores against Laplace on the identical series and windows.</p>

    <h2>Standalone</h2>
    <p>The model's own predictive, run zero-shot, scored per series against Laplace. Win,
      draw and loss are decided one series at a time. Each series has a rolling test window
      of {TEST} one-step-ahead points, and both forecasters are scored on the same points. For
      each point take the difference of log predictive densities,
      <code>d<sub>t</sub> = log p<sub>model</sub>(y<sub>t</sub>) &minus;
      log p<sub>Laplace</sub>(y<sub>t</sub>)</code>, with each log density floored at
      &minus;20 first. The series' mean <code>d&#772;</code> is tested against zero by a
      <a href="/draws.html">Diebold&ndash;Mariano test</a>: the standard error is Newey&ndash;West
      with a Bartlett kernel and lag round(n<sup>1/3</sup>). The model <em>wins</em> the series
      if <code>d&#772; &gt; 1.96&middot;SE</code>, <em>loses</em> it if
      <code>d&#772; &lt; &minus;1.96&middot;SE</code>, and otherwise the series is a
      <em>draw</em>; a series with fewer than eight finite differences is a draw. A draw
      says the {TEST} points cannot separate the two forecasters at the 5% level. It does not
      say they are equal. With a window this short both win and loss counts understate the
      true rates, and the median &Delta;LL is the better measure of size. Counts are over the
      series both arms cover.</p>
    {standalone_tables(model, vs, cov)}

    {variants_section(model, vs, cov)}

    <h2>Star plot</h2>
    <p>{model['name']} standalone against Laplace, on the same six regime axes as the site's
      <a href="/challengers.html">standalone radar</a>. Each radius is
      <code>(wins + &frac12;&middot;ties) / n</code> divided by one half, so an even split
      with Laplace sits on the dashed 1.0 ring; outward beats Laplace more often, inward
      less. Here a series counts as a win when the model's mean per-series log score exceeds
      Laplace's by any amount, and as a tie only at exact equality: the same rule the
      comparison radar uses, and a different one from the Diebold&ndash;Mariano win, draw and
      loss above, which fold statistically unresolved differences into draws. The two
      agree on direction and differ in how they treat small gaps. The solid polygon is the headline arm and
      the dashed grey one, where present, is the tight nine-decile reconstruction. The
      M4-hourly set splits into soft and hard waveforms by corpus order, matching that
      radar.</p>
    <figure style="margin:16px 0 6px">
      {svg}
    </figure>

    {combined_section(model, vs, cov)}

    <h2>Protocol</h2>
    <p>Fixed 128-length context, rolling one-step test window, no fitting, each model in its
      own environment. Strata split the cached FRED universe and the M4-hourly set by
      frequency and regime. Full method on the <a href="/sidecar.html">sidecar pattern</a>
      page and in the <a href="/guide.html">methodology</a>.</p>

    {external_section(model)}

    {arch_section(model)}
  </main>

  <footer>
    <a href="https://github.com/microprediction/skaters">Source</a> &middot;
    Part of the <a href="https://github.com/microprediction">microprediction</a> family.
  </footer>
</body>
</html>
"""


FAIR_BASES = ["Timestral-209M(q21)", "t0-gamma(q21)", "TimesFM3(wide)", "TimesFM(wide)",
              "TiRex(wide)", "Chronos(wide)", "PyMC"]
FAIR_SHORT = {"Timestral-209M(q21)": "Timestral", "t0-gamma(q21)": "t0-gamma", "TimesFM3(wide)": "TimesFM3",
              "TimesFM(wide)": "TimesFM", "TiRex(wide)": "TiRex", "Chronos(wide)": "Chronos",
              "PyMC": "PyMC-forecast"}
SIDECAR = os.path.join(os.path.dirname(BENCH), "docs", "sidecar.html")


def sidecar_fairbase_section(vs, cov):
    """The cross-model reading of the sandwich arms on the fair bases, rendered
    from the summary CSVs into docs/sidecar.html between the fairbase markers."""
    arms = ["", "+lap", "~lap", "@lap", "&lap"]
    # table 1: median dLL by arm, two economic strata
    t1 = []
    for k, _s, long in STRATA:
        if k not in ("weekly:econ", "monthly:econ"):
            continue
        for b in FAIR_BASES:
            if (k, b) not in vs:
                continue
            cells = []
            for a in arms:
                r = vs.get((k, b + a))
                cells.append(f'<td class="num">{float(r["med_dLL"]):+.3f} <span style="color:var(--muted)">({int(r["n_series"]):,})</span></td>'
                             if r else '<td class="num">&ndash;</td>')
            t1.append(f'<tr><td>{long}</td><td>{FAIR_SHORT[b]}</td>{"".join(cells)}</tr>')
    # table 2: loss rate standalone -> &lap, every stratum x base
    t2 = []
    for k, _s, long in STRATA:
        cells = []
        for b in FAIR_BASES:
            r, q = vs.get((k, b)), vs.get((k, b + "&lap"))
            if r and q:
                cells.append(f'<td class="num">{fmt_pct(int(r["loss"]) / (int(r["n_series"]) or 1))} &rarr; '
                             f'{fmt_pct(int(q["loss"]) / (int(q["n_series"]) or 1))}</td>')
            else:
                cells.append('<td class="num">&ndash;</td>')
        t2.append(f'<tr><td>{long}</td>{"".join(cells)}</tr>')
    # computed ranges for the prose
    def rng(suffix):
        v = [float(c["cov_central90"]) for (k, m), c in cov.items()
             if any(m == b + suffix for b in FAIR_BASES) and k in dict((x[0], 1) for x in STRATA)]
        return (min(v), max(v)) if v else (float("nan"), float("nan"))
    cs, ca, cp = rng(""), rng("@lap"), rng("&lap")
    econ = [k for k, _s, _l in STRATA if k.endswith(":econ") and k != "m4-hourly:econ"]
    longname = {k: short for k, short, _l in STRATA}
    def dmed(suffix, strata=econ):
        d = {(k, b): float(vs[(k, b + suffix)]["med_dLL"]) - float(vs[(k, b)]["med_dLL"])
             for k in strata for b in FAIR_BASES if (k, b + suffix) in vs and (k, b) in vs}
        lo, hi = min(d, key=d.get), max(d, key=d.get)
        return d[lo], d[hi], lo, hi, sum(1 for v in d.values() if v < 0), len(d)
    dr, dp = dmed("~lap"), dmed("@lap")
    da = dmed("&lap", [k for k, _s, _l in STRATA])
    def lossrate(k, m):
        return int(vs[(k, m)]["loss"]) / (int(vs[(k, m)]["n_series"]) or 1)
    worse = [(k, b) for k, _s, _l in STRATA for b in FAIR_BASES
             if (k, b + "&lap") in vs and (k, b) in vs and lossrate(k, b + "&lap") > lossrate(k, b)]
    worse_amp = len(worse)
    worse_txt = "; ".join(f"{FAIR_SHORT[b]} on {longname[k]}" for k, b in worse) or "none"
    cells_total = sum(1 for k, _s, _l in STRATA for b in FAIR_BASES if (k, b + "&lap") in vs and (k, b) in vs)
    heads = "".join(f"<th>{FAIR_SHORT[b]}</th>" for b in FAIR_BASES)
    # the reverse sandwich: laplace as the base, PyMC on laplace's normal scores
    rev = []
    for k, short, _l in STRATA:
        r = vs.get((k, "laplace@PyMC"))
        if r:
            rev.append(f"{short} {float(r['med_dLL']):+.3f} ({r['win']}W/{r['draw']}D/{r['loss']}L of {r['n_series']})")
    rev_txt = "; ".join(rev)
    return f"""<!-- fairbase:begin (generated by benchmarks/foundation_pages.py; do not edit by hand) -->
    <h2>On the fair bases</h2>
    <p>The arms above were built on the tight reconstruction, and part of what they repaired was the
      reconstruction. The same four sandwiches have now been run on the fair bases: Timestral-209M and
      t0-gamma on their native 21 levels, and TimesFM 3.0, TimesFM 2.5, TiRex and Chronos through the
      generous reconstruction, plus the PyMC-forecast model (a Student-t regression on lagged
      changes, fit by ADVI) on the monthly stratum. Each arm is paired with its standalone run on
      identical series and windows; <code>~lap</code> and <code>@lap</code> need a longer warm-up
      window, so their series counts are smaller. Median per-series &Delta; log-likelihood against
      Laplace, in nats, positive meaning better than Laplace, with the number of series:</p>
    <table>
      <thead><tr><th>stratum</th><th>base</th><th class="num">standalone</th><th class="num">+lap</th>
      <th class="num">~lap</th><th class="num">@lap</th><th class="num">&amp;lap</th></tr></thead>
      <tbody>
      {chr(10).join(t1)}
      </tbody>
    </table>
    <p>With no reconstruction defect to repair, the wraps mostly cost accuracy. Replacing the model's
      scale with Laplace's residual scale (<code>~lap</code>) lowers the median in {dr[4]} of {dr[5]}
      economic cells, by {dr[0]:+.2f} ({FAIR_SHORT[dr[2][1]]}, {longname[dr[2][0]]}) to
      {dr[1]:+.2f} nats ({FAIR_SHORT[dr[3][1]]}, {longname[dr[3][0]]}). Forecasting the model's normal
      scores (<code>@lap</code>) lowers it in {dp[4]} of {dp[5]}, from {dp[0]:+.2f}
      ({FAIR_SHORT[dp[2][1]]}, {longname[dp[2][0]]}) to {dp[1]:+.2f}
      ({FAIR_SHORT[dp[3][1]]}, {longname[dp[3][0]]}): it still helps the weakest base and costs the
      strongest. The standalone fair bases cover {cs[0]:.2f} to {cs[1]:.2f} at the 90% level;
      <code>@lap</code> pushes that to {ca[0]:.2f} to {ca[1]:.2f}, past the target, and
      <code>&amp;lap</code> sits at {cp[0]:.2f} to {cp[1]:.2f}. Loss rate against Laplace,
      standalone &rarr; <code>&amp;lap</code>:</p>
    <table>
      <thead><tr><th>stratum</th>{heads}</tr></thead>
      <tbody>
      {chr(10).join(t2)}
      </tbody>
    </table>
    <p>The portfolio lowers the loss rate in {cells_total - worse_amp} of {cells_total} base-stratum
      cells; the exceptions are {worse_txt}. Its median moves by {da[0]:+.2f} ({FAIR_SHORT[da[2][1]]}, {longname[da[2][0]]}) to
      {da[1]:+.2f} nats ({FAIR_SHORT[da[3][1]]}, {longname[da[3][0]]}) against the standalone base:
      a strong base gives up part of its lead for the lower loss rate, a weak base is pulled most of
      the way back to Laplace. The reading for the strongest base is on
      <a href="/foundation/timestral.html">Timestral's page</a>: no sandwich improves it at the
      median, and the portfolio is the safe way to run it. Each model's page carries the full
      per-stratum table with loss rates and coverage.</p>
    <p>The reverse sandwich was also run: laplace as the base, with the PyMC regression forecasting
      laplace's own normal scores and its posterior mixture inverted through laplace's predictive.
      An earlier version of the home-page figure showed this construction edging laplace, from a
      July study with a frozen pre-test fit and a typed speed table. Through the canonical protocol,
      paired against laplace on the first 500 series of each economic stratum, the median is below
      zero on every stratum: {rev_txt}. That claim is withdrawn.</p>
    <!-- fairbase:end -->"""


def write_sidecar(vs, cov):
    html = open(SIDECAR).read()
    a, b = "<!-- fairbase:begin", "<!-- fairbase:end -->"
    i, j = html.index(a), html.index(b) + len(b)
    html = html[:i] + sidecar_fairbase_section(vs, cov) + html[j:]
    open(SIDECAR, "w").write(html)
    print("[page] sidecar.html fair-base section")


def main():
    os.makedirs(FDIR, exist_ok=True)
    vs, cov = load_vs(), load_cov()
    import summarize_canonical as sc
    print("[radar] loading per-step store ...", flush=True)
    per_series = os.path.join(BENCH, "canonical_per_series.csv")
    if os.path.exists(per_series):
        needed = {"laplace"}
        for m in MODELS.values():
            needed.update(k for k in (m.get("key"), m.get("tight_key")) if k)
            needed.update(v[0] for v in m.get("variants", []))
        radar = compute_radar_from_per_series(per_series, needed)
    else:
        radar = compute_radar(sc.load_all())
    print(f"[radar] {len(radar)} methods over {len(RADAR_AXES)} regime axes", flush=True)
    for slug, model in MODELS.items():
        html = build_page(slug, model, vs, cov, radar)
        open(os.path.join(FDIR, f"{slug}.html"), "w").write(html)
        print(f"[page] foundation/{slug}.html")
    write_sidecar(vs, cov)
    sweep_nav()


if __name__ == "__main__":
    main()
