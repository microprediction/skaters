"""Cost comparison: laplace against the foundation models, and the site page.

Accuracy studies live in the results store; this is the RUNTIME axis they do not
record. A distributional forecaster is only interesting at a stated cost, so the
numbers here are meant to be published alongside the accuracy tables rather than
quoted from memory.

Two regimes are reported, because they disagree and a single number hides the
argument:

  COLD  one forecast for a series never seen before, given L history points.
        This is the benchmark protocol. Foundation models BATCH here and that is
        decisive: chronos falls ~10x per series from batch 1 to batch 64, so
        quoting unbatched inference flatters laplace. laplace has to consume the
        L history points to warm up, so it is at its WORST in this regime.

  WARM  one new observation arrives on a series already being tracked; emit an
        updated forecast. laplace is ONLINE: one state update, independent of
        history length. A foundation model carries no state, so it must re-run
        the whole forward pass over a shifted window. This is where the gap is
        large, and it is the regime a live deployment actually runs in.

Both the Rust core (skaters_fast) and the pure-Python reference are timed, since
they differ by an order of magnitude and a published ratio has to say which one it means.

    PYTHONPATH=src:benchmarks .venv-gifteval/bin/python benchmarks/perf_compare.py
    ... writes benchmarks/perf_results.json and docs/performance.html

Models that live in their own virtual environment (Timestral, t0-gamma,
TimesFM 3.0, Sundial) are measured there with PERF_ONLY=<group>, which
replaces that group's rows in perf_results.json and re-renders the page,
so one results file carries every model measured on the same machine:

    PERF_ONLY=timestral PYTHONPATH=src:benchmarks .venv-timestral/bin/python benchmarks/perf_compare.py
    PERF_ONLY=t0        PYTHONPATH=src:benchmarks .venv-t0/bin/python        benchmarks/perf_compare.py
    PERF_ONLY=timesfm3  PYTHONPATH=src:benchmarks .venv-timesfm3/bin/python  benchmarks/perf_compare.py
    PERF_ONLY=sundial   PYTHONPATH=src:benchmarks .venv-sundial/bin/python   benchmarks/perf_compare.py
    PERF_ONLY=timeh2o   PYTHONPATH=src:benchmarks .venv-timeh2o/bin/python   benchmarks/perf_compare.py
    PERF_ONLY=learned   PERF_LEARNED_CKPT=benchmarks/learned_ckpt/monthly_k1_swa5.pt \
                        PYTHONPATH=src:benchmarks .venv-kumo/bin/python      benchmarks/perf_compare.py
    PERF_ONLY=classical2 PYTHONPATH=src:benchmarks .venv-sota/bin/python     benchmarks/perf_compare.py
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json
import logging
import platform
import statistics as st
import subprocess
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
try:
    import torch                                                # noqa: E402
except ModuleNotFoundError:                                     # a venv without torch (csp) times no torch model
    torch = None

THREADS = int(os.environ.get("TORCH_THREADS", "1"))
if torch is not None:
    torch.set_num_threads(THREADS)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = int(os.environ.get("PERF_L", "256"))
H = int(os.environ.get("PERF_H", "12"))
NSER = int(os.environ.get("PERF_N", "64"))
LEV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BATCHES = (1, 16, 64)

_rng = np.random.default_rng(0)
CTX = [np.cumsum(_rng.standard_normal(L)).astype(np.float32) for _ in range(NSER)]


def med(fn, reps=3):
    return st.median([(lambda t0: (fn(), time.perf_counter() - t0)[1])(time.perf_counter())
                      for _ in range(reps)])


def stamp():
    ver = "unknown"
    with open(os.path.join(ROOT, "pyproject.toml")) as fh:
        for line in fh:
            if line.startswith("version = "):
                ver = line.split('"')[1]
                break
    try:
        sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:                                            # noqa: BLE001
        sha = "nogit"
    return {"version": ver, "commit": sha, "python": platform.python_version(),
            "machine": f"{platform.system()} {platform.machine()}",
            "torch_threads": THREADS, "context": L, "horizon": H, "series": NSER,
            "date": time.strftime("%Y-%m-%d")}


PERF_ONLY = os.environ.get("PERF_ONLY", "")

# model-name prefixes owned by each PERF_ONLY group (rows replaced on merge)
GROUPS = {
    "timestral": ("Timestral-",),
    "t0": ("t0-gamma",),
    "timesfm3": ("TimesFM-3.0",),
    "sundial": ("Sundial-",),
    "timeh2o": ("TimeH2O-",),
    "learned": ("laplace++",),
    "classical2": ("AutoTheta", "GARCH-t", "ARIMA (order fixed"),
    # #329 models, timed through the study's own adapter functions
    "chronos2": ("Chronos-2",),
    "tirex2": ("TiRex-2",),
    "toto2": ("Toto 2.0",),
    "ttm3": ("TTM-R3",),
    "moirai2": ("Moirai 2.0",),
    "tinycast": ("TinyCast",),
    # #355 models and the conformal baseline, each in its own venv
    "simons": ("Simons-297M", "Simons-60M"),
    "ciproto": ("ci-proto",),
    "hirondel": ("Hirondel-7M",),
    "iamtime": ("iAmTime-base",),
    "timessm": ("TimeSSM-2.5M",),
    "csp": ("CSP",),
}


def _adapters():
    """arm_adapters with the #329 adapters: PERF_ARM_ADAPTERS names the file when
    this checkout's copy predates them."""
    path = os.environ.get("PERF_ARM_ADAPTERS")
    if not path:
        import arm_adapters
        return arm_adapters
    import importlib.util
    spec = importlib.util.spec_from_file_location("arm_adapters_329", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fresh(aa, fn):
    """Call an adapter's quantile function with its one-window caches cleared, so a
    repeated timing call pays for the forward pass."""
    def call(cs, **kw):
        for memo in ("_ttm3_memo", "_moirai2_memo", "_tinycast_memo", "_QMEMO"):
            if hasattr(aa, memo):
                getattr(aa, memo).clear()
        return fn(np.asarray(cs, dtype=np.float32), h=1, **kw)
    return call


PERF_ARMS = [a for a in os.environ.get("PERF_ARMS", "").split(",") if a]


def measure_arms(arms):
    """Time any arm in arm_adapters' registry through the study's own adapter, so a
    model needs no timing code of its own. Run with FM_TEST=1: each call is then one
    forecast from one context (the warm regime of a stateless model: its full forward
    pass, nothing amortised over a batch). The first call loads the model and is not
    counted; the median of the next PERF_ARM_REPS calls, each on a different weekly
    series, is the row."""
    import foundation_study as fs
    if fs.TEST != 1:
        raise SystemExit("PERF_ARMS needs FM_TEST=1 (one forecast per call)")
    aa = _adapters()
    reg = aa.make_registry(1)
    reps = int(os.environ.get("PERF_ARM_REPS", "12"))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preds", "_corpus_weekly.jsonl")
    series = []
    with open(path) as fh:
        for line in fh:
            ch = json.loads(line)["ch"][-fs.HIST:]
            if len(ch) >= fs.CTX + 50 and len(set(ch[-64:])) > 10:
                series.append(ch)
            if len(series) > reps:
                break
    rows = []
    for arm in arms:
        if arm not in reg:
            rows.append({"model": arm, "arm": arm, "regime": "warm", "ms": float("nan"), "note": "not in the registry"})
            continue
        f = reg[arm]
        if f(series[0]) is None:
            rows.append({"model": arm, "arm": arm, "regime": "warm", "ms": float("nan"), "note": "adapter returned nothing"})
            continue
        ts = []
        for ch in series[1:reps + 1]:
            t = time.perf_counter()
            f(ch)
            ts.append(time.perf_counter() - t)
        rows.append({"model": arm, "arm": arm, "regime": "warm", "ms": st.median(ts) * 1000,
                     "note": "one forecast through the study adapter (perf_compare PERF_ARMS)"})
        print(f"   {arm:36s} {st.median(ts) * 1000:10.2f} ms", flush=True)
    return rows


def run_arms_auto(arms):
    """Time each arm in the venv week_study.MODELS gives it, one at a time."""
    import week_study
    here = os.path.dirname(os.path.abspath(__file__))
    for arm in arms:
        venv = week_study.MODELS.get(arm, (".venv-sota",))[0]
        py = os.path.join(ROOT, venv, "bin", "python")
        env = dict(os.environ, PERF_ARMS=arm, FM_TEST="1", PERF_ARMS_AUTO="",
                   PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), here]))
        print(f"[perf] {arm} in {venv}", flush=True)
        subprocess.run([py, "-W", "ignore", os.path.join(here, "perf_compare.py")], env=env, cwd=ROOT)


def measure_only(group):
    """Measure one venv-bound group; everything else is left to the main run."""
    rows = []

    def add(model, regime, ms, note):
        rows.append({"model": model, "regime": regime, "ms": ms, "note": note})

    def fm(name, call, params):
        try:
            call(CTX[:2])
        except Exception as e:                                   # noqa: BLE001
            add(name, "cold", float("nan"), f"unavailable: {type(e).__name__}: {str(e)[:70]}")
            return
        for bs in BATCHES:
            def run(bs=bs):
                for i in range(0, NSER, bs):
                    call(CTX[i:i + bs])
            add(name, f"cold b={bs}", med(run) / NSER * 1000, f"{params}, batched")
        add(name, "warm", med(lambda: call(CTX[:1]), reps=5) * 1000, "stateless: full re-forward")

    if group == "timestral":
        from timestral import TimestralForecaster
        import arm_adapters as aa
        for size, params in (("209M", "209M params"), ("28M", "28M params")):
            m = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{size}", device="cpu",
                                                    revision=aa.TIMESTRAL_REVISIONS[size])
            def c_ts(cs, m=m):
                m.forecast(np.asarray(cs, dtype=np.float32)[:, None, :], prediction_length=1,
                           symmetric_averaging=False, clip_nonnegative=False)
            fm(f"Timestral-{size}", c_ts, params)
    elif group == "t0":
        import torch
        from t0 import T0Forecaster
        import arm_adapters as aa
        m = T0Forecaster.from_pretrained(aa.T0_MODEL_ID, revision=aa.T0_MODEL_REVISION).eval()
        def c_t0(cs):
            with torch.no_grad():
                m.predict(torch.from_numpy(np.asarray(cs, dtype=np.float32)), horizon=1,
                          quantile_levels=aa.LEVELS21, trim_leading_missing=True,
                          symmetric_averaging=False, clip_nonnegative=False, snap_integers=False)
        fm("t0-gamma", c_t0, "256M params")
    elif group == "timesfm3":
        from timesfm3 import TimesFM3Evaluator, ModelConfig
        m = TimesFM3Evaluator(ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch",
                                          per_core_batch_size=64, device="cpu"))
        def c_tf3(cs):
            list(m.predict_batch([np.asarray(c, dtype=np.float32) for c in cs], horizon=1,
                                 return_quantiles=True, use_symmetric_averaging=False,
                                 make_positive=False, univariate=True))
        fm("TimesFM-3.0", c_tf3, "3.0 checkpoint")
    elif group == "sundial":
        import torch
        from transformers import AutoModelForCausalLM
        sd = AutoModelForCausalLM.from_pretrained("thuml/sundial-base-128m", trust_remote_code=True).eval()
        def c_sd(cs):
            with torch.no_grad():
                sd.generate(torch.tensor(np.asarray(cs, dtype=np.float32)), num_samples=30, max_new_tokens=1)
        fm("Sundial-base-128m", c_sd, "128M params, 30 sample paths")
    elif group == "timeh2o":
        from h2ofm import TimeH2O
        m = TimeH2O.from_pretrained("h2oai/timeh2o-v1", device="cpu",
                                    revision="c5569904b2a718ca59f4b3f375c42ffeb782f460")
        def c_h2o(cs):
            m.forecast_many(np.asarray(cs, dtype=np.float32), horizon=1, quantile_levels=tuple(LEV),
                            clip_nonnegative=False, snap_integer=False)
        fm("TimeH2O-v1", c_h2o, "108.8M params")
    elif group == "learned":
        # laplace++: online like laplace, so cold = replay the history, warm = one update
        import torch
        from skaters.torch.learned import LearnedLaplace
        ck = torch.load(os.environ["PERF_LEARNED_CKPT"], map_location="cpu", weights_only=False)
        m = LearnedLaplace(k=1, pi_lap=float(ck.get("pi_lap", 0.25)))
        m.load_state_dict(ck["state_dict"]); m.eval()
        def replay(c):
            st_ = None
            with torch.no_grad():
                for y in c:
                    _, st_ = m(float(y), st_)
            return st_
        warm_state = replay(CTX[0])
        add("laplace++ (torch) k=1", "cold", med(lambda: replay(CTX[0]), reps=3) * 1000,
            f"replays {L} points")
        import copy
        def one(st0=warm_state):
            with torch.no_grad():
                m(float(CTX[1][0]), copy.deepcopy(st0))
        def copy_only(st0=warm_state):
            copy.deepcopy(st0)
        t = (med(lambda: [one() for _ in range(20)], reps=5) - med(lambda: [copy_only() for _ in range(20)], reps=5)) / 20
        add("laplace++ (torch) k=1", "warm", t * 1000, "one online update")
    elif group == "classical2":
        from statsforecast.models import ARIMA, AutoARIMA, AutoTheta
        def one_theta(c):
            mm = AutoTheta(season_length=1)
            mm.fit(np.asarray(c, dtype=np.float64)); mm.predict(h=1)
        one_theta(CTX[0][:128])
        t = med(lambda: one_theta(CTX[0]), reps=3) * 1000
        add("AutoTheta (refit)", "cold", t, f"fit on {L} points")
        add("AutoTheta (refit)", "warm", t, "refits from scratch every step")
        # the contexts are random walks, on which the search picks (0,1,0) with nothing
        # to fit; time a representative order with coefficients instead
        p_, d_, q_ = 1, 1, 1
        def one_arima(c):
            mm = ARIMA(order=(p_, d_, q_), season_length=1)
            mm.fit(np.asarray(c, dtype=np.float64)); mm.predict(h=1)
        one_arima(CTX[0][:128])
        t = med(lambda: one_arima(CTX[0]), reps=3) * 1000
        add("ARIMA (order fixed, refit)", "cold", t, "a typical order, (1,1,1); the leaderboard arm searches the order once per series and refits coefficients every step")
        add("ARIMA (order fixed, refit)", "warm", t, "coefficients refit every step, as the AutoARIMA leaderboard arm")
        from arch import arch_model
        def one_garch(c):
            r = arch_model(np.diff(np.asarray(c, dtype=np.float64)), mean="Constant", vol="GARCH",
                           p=1, q=1, dist="t", rescale=True).fit(disp="off")
            r.forecast(horizon=1)
        one_garch(CTX[0][:128])
        t = med(lambda: one_garch(CTX[0]), reps=3) * 1000
        add("GARCH-t (refit)", "cold", t, f"fit on {L} points")
        add("GARCH-t (refit)", "warm", t, "refits from scratch every step")
    elif group in ("chronos2", "tirex2", "toto2", "ttm3", "moirai2", "tinycast"):
        aa = _adapters()
        if group == "chronos2":
            fm("Chronos-2", _fresh(aa, aa.chronos2_quantiles_from_contexts), "120M params")
        elif group == "tirex2":
            fm("TiRex-2", _fresh(aa, aa.tirex2_quantiles_from_contexts), "38.4M params (univariate)")
        elif group == "toto2":
            for size, params in (("313m", "313M params"), ("2.5B", "2.45B params")):
                q = _fresh(aa, aa.toto2_quantiles_from_contexts)
                fm(f"Toto 2.0 {size.upper()}", lambda cs, q=q, s=size: q(cs, size=s), params)
        elif group == "ttm3":
            fm("TTM-R3", _fresh(aa, aa.ttm3_quantiles_from_contexts), "1.48M params")
        elif group == "moirai2":
            fm("Moirai 2.0 small", _fresh(aa, aa.moirai2_quantiles_from_contexts), "11.4M params")
        elif group == "tinycast":
            fm("TinyCast", _fresh(aa, aa.tinycast_quantiles_from_contexts), "146.5K params")
    elif group in ("simons", "ciproto", "hirondel", "iamtime", "timessm"):
        aa = _adapters()
        if group == "simons":
            for size, params in (("60M", "60.3M params"), ("297M", "297.2M params")):
                q = _fresh(aa, aa.simons_quantiles_from_contexts)
                fm(f"Simons-{size}", lambda cs, q=q, s=size: q(cs, size=s), params)
        elif group == "ciproto":
            fm("ci-proto", _fresh(aa, aa.ciproto_quantiles_from_contexts), "167.2M params")
        elif group == "hirondel":
            fm("Hirondel-7M", _fresh(aa, aa.hirondel_quantiles_from_contexts), "7.5M params")
        elif group == "iamtime":
            fm("iAmTime-base", _fresh(aa, aa.iamtime_quantiles_from_contexts), "302.1M params (21 levels)")
        elif group == "timessm":
            fm("TimeSSM-2.5M", _fresh(aa, aa.timessm_quantiles_from_contexts), "2.5M params")
    elif group == "csp":
        # the conformal baseline: one fit on the context and one h=1 draw block,
        # as the study's adapter does at every step (refit each step, 256 samples)
        from csp_forecaster import ConformalSeasonalPool
        aa = _adapters()
        kw = aa.CSP_VARIANTS["default"]
        def one_csp(cs):
            for c in cs:
                f = ConformalSeasonalPool(random_state=np.random.default_rng(0), **kw).fit(
                    np.asarray(c, dtype=np.float64), seasonal_period=12)
                f.predict(H=1, n_samples=aa.CSP_NSAMPLES)
        fm("CSP", one_csp, "csp-forecaster 0.2.0, refit per forecast")
    else:
        raise SystemExit(f"unknown PERF_ONLY group {group!r}; have {sorted(GROUPS)}")
    return rows


def measure():
    rows = []

    def add(model, regime, ms, note):
        rows.append({"model": model, "regime": regime, "ms": ms, "note": note})

    import skaters_fast
    from skaters.api import laplace as py_laplace

    for k in (1, H):
        def cold(k=k):
            for c in CTX:
                g = skaters_fast.laplace(k)
                for y in c:
                    g.step(float(y))
        add(f"laplace (Rust) k={k}", "cold", med(cold) / NSER * 1000, f"replays {L} points")
        f = skaters_fast.laplace(k)
        for y in CTX[0]:
            f.step(float(y))

        def warm(f=f):
            for _ in range(500):
                f.step(1.0)
        add(f"laplace (Rust) k={k}", "warm", med(warm) / 500 * 1000, "one online update")

    def cold_py():
        for c in CTX[:8]:
            s = None
            g = py_laplace(1)
            for y in c:
                _, s = g(float(y), s)
    add("laplace (Python) k=1", "cold", med(cold_py) / 8 * 1000, f"replays {L} points")

    s = None
    g = py_laplace(1)
    for y in CTX[0]:
        _, s = g(float(y), s)

    def warm_py(g=g, s=s):
        st_ = s
        for _ in range(300):
            _, st_ = g(1.0, st_)
    add("laplace (Python) k=1", "warm", med(warm_py) / 300 * 1000, "one online update")

    def fm(name, call, params):
        try:
            call(CTX[:2])
        except Exception as e:                                   # noqa: BLE001
            add(name, "cold", float("nan"),
                f"unavailable: {type(e).__name__}: {str(e)[:70]}")
            return
        for bs in BATCHES:
            def run(bs=bs):
                for i in range(0, NSER, bs):
                    call(CTX[i:i + bs])
            add(name, f"cold b={bs}", med(run) / NSER * 1000, f"{params}, batched")
        add(name, "warm", med(lambda: call(CTX[:1]), reps=5) * 1000,
            "stateless: full re-forward")

    try:
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small",
                                                   device_map="cpu",
                                                   torch_dtype=torch.float32)

        def c_chronos(cs):
            with torch.no_grad():
                pipe.predict_quantiles(inputs=[torch.tensor(c) for c in cs],
                                       prediction_length=H, quantile_levels=LEV)
        fm("Chronos-Bolt-small", c_chronos, "48M params")
    except Exception as e:                                       # noqa: BLE001
        add("Chronos-Bolt-small", "cold", float("nan"), f"load failed: {type(e).__name__}")

    try:
        from tirex import load_model
        tx = load_model("NX-AI/TiRex", device="cpu", backend="torch")

        def c_tirex(cs):
            tx.forecast(context=torch.tensor(np.stack(cs)), prediction_length=H,
                        output_type="numpy")
        fm("TiRex", c_tirex, "35M params, xLSTM")
    except Exception as e:                                       # noqa: BLE001
        add("TiRex", "cold", float("nan"), f"load failed: {type(e).__name__}")

    try:
        # Convention copied from foundation_study.timesfm_dists: the 2.5 torch
        # class plus an explicit compile(), not the older TimesFm(hparams=...)
        # constructor, which does not exist in this version.
        import timesfm as _tfm
        M = _tfm.TimesFM_2p5_200M_torch
        tfm = M.from_pretrained(M.DEFAULT_REPO_ID)
        tfm.compile(_tfm.ForecastConfig(max_context=L, max_horizon=H,
                                        normalize_inputs=True,
                                        use_continuous_quantile_head=True,
                                        per_core_batch_size=64))

        def c_timesfm(cs):
            tfm.forecast(horizon=H, inputs=[c.astype(np.float32) for c in cs])
        fm("TimesFM-2.5-200M", c_timesfm, "200M params")
    except Exception as e:                                       # noqa: BLE001
        add("TimesFM-2.5-200M", "cold", float("nan"), f"load failed: {type(e).__name__}")

    # ---- classical models that REFIT. This is the honest upper end of the cost
    # range and the sharpest contrast to an online update: a refitting model pays
    # its whole fit again for every new observation, so its warm cost IS its cold
    # cost. Batching does not exist for them, hence one column.
    try:
        from statsforecast.models import AutoARIMA
        def one_arima(c):
            m = AutoARIMA(season_length=1)
            m.fit(np.asarray(c, dtype=np.float64))
            m.predict(h=H)
        one_arima(CTX[0][:128])                                  # warm up numba/JIT
        t = med(lambda: one_arima(CTX[0]), reps=3) * 1000
        add("AutoARIMA (refit)", "cold", t, f"fit on {L} points")
        add("AutoARIMA (refit)", "warm", t, "refits from scratch every step")
    except Exception as e:                                       # noqa: BLE001
        add("AutoARIMA (refit)", "cold", float("nan"), f"unavailable: {type(e).__name__}")

    try:
        from statsforecast.models import AutoETS
        def one_ets(c):
            m = AutoETS(season_length=1)
            m.fit(np.asarray(c, dtype=np.float64))
            m.predict(h=H)
        one_ets(CTX[0][:128])
        t = med(lambda: one_ets(CTX[0]), reps=3) * 1000
        add("AutoETS (refit)", "cold", t, f"fit on {L} points")
        add("AutoETS (refit)", "warm", t, "refits from scratch every step")
    except Exception as e:                                       # noqa: BLE001
        add("AutoETS (refit)", "cold", float("nan"), f"unavailable: {type(e).__name__}")

    try:
        import pandas as pd
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        def one_prophet(c):
            df = pd.DataFrame({"ds": pd.date_range("2000-01-01", periods=len(c), freq="D"),
                               "y": np.asarray(c, dtype=float)})
            m = Prophet(uncertainty_samples=0)
            m.fit(df)
            m.predict(m.make_future_dataframe(periods=H, freq="D").iloc[-H:])
        one_prophet(CTX[0][:64])
        t = med(lambda: one_prophet(CTX[0]), reps=2) * 1000
        add("Prophet (refit)", "cold", t, f"fit on {L} points")
        add("Prophet (refit)", "warm", t, "refits from scratch every step")
    except Exception as e:                                       # noqa: BLE001
        add("Prophet (refit)", "cold", float("nan"), f"unavailable: {type(e).__name__}")

    return rows


def render(rows, meta):
    by = {(r["model"], r["regime"]): r["ms"] for r in rows}
    py_rust = by[("laplace (Python) k=1", "warm")] / by[("laplace (Rust) k=1", "warm")]
    import sys
    sys.path.insert(0, os.path.join(ROOT, "docs"))
    from sweep_nav import CANONICAL                              # one nav source of truth

    warm = {r["model"]: r["ms"] for r in rows if r["regime"] == "warm"}
    base = warm.get("laplace (Rust) k=1")
    best_cold = {}
    for r in rows:
        if r["regime"].startswith("cold"):
            m = r["model"]
            if r["ms"] == r["ms"] and (m not in best_cold or r["ms"] < best_cold[m][0]):
                best_cold[m] = (r["ms"], r["regime"])

    def tr(r):
        ms = "n/a" if r["ms"] != r["ms"] else f"{r['ms']:.4f}"
        return (f"      <tr><td>{r['model']}</td><td>{r['regime']}</td>"
                f"<td class=num>{ms}</td><td class=note>{r['note']}</td></tr>")

    ratio_rows = "\n".join(
        f"      <tr><td>{m}</td><td class=num>{v:.4f}</td>"
        f"<td class=num>{v / base:,.0f}&times;</td></tr>"
        for m, v in sorted(warm.items(), key=lambda kv: kv[1]) if v == v and m != "laplace (Rust) k=1")
    cold_rows = "\n".join(
        f"      <tr><td>{m}</td><td class=num>{v[0]:.4f}</td><td class=note>{v[1]}</td></tr>"
        for m, v in sorted(best_cold.items(), key=lambda kv: kv[1][0]))

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>skaters &mdash; performance</title>
  <meta name="description" content="Measured cost of laplace against foundation models, in both the batch-benchmark regime and the streaming regime a deployment actually runs in." />
  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="skaters" />
  <meta property="og:title" content="skaters &mdash; performance" />
  <meta property="og:description" content="Measured cost of laplace against foundation models, batch and streaming." />
  <meta property="og:url" content="https://skaters.microprediction.org/performance.html" />
  <meta name="twitter:card" content="summary" />
  <link rel="stylesheet" href="./academic.css?v=20261117" />
  <style>
    .lede {{ color: #555; margin: 0 0 28px; font-size: 1.05em; }}
    table.perf {{ border-collapse: collapse; margin: 0 0 26px; width: 100%; }}
    table.perf th, table.perf td {{ border-bottom: 1px solid #e3e3e3; padding: 6px 10px;
      text-align: left; font-size: 0.95em; }}
    table.perf th {{ border-bottom: 2px solid #bbb; font-weight: 600; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    td.note {{ color: #777; font-size: 0.88em; }}
    .caveats li {{ margin-bottom: 7px; }}
    .links a {{ text-decoration: none; }}
    .links a:hover {{ text-decoration: underline; }}
    pre code {{ font-size: 0.9em; }}
    .stamp {{ color: #888; font-size: 0.88em; font-style: italic; }}
  </style>
</head>
<body>
{CANONICAL}

  <main>
    <h1>Performance</h1>
    <p class="lede">What a forecast costs. Accuracy comparisons live on the
      <a href="/benchmarks.html">benchmarks page</a>; this is the runtime axis, measured
      on one machine with every model given the same core budget. There are two regimes
      and they disagree, so both are reported.</p>

    <h2>Streaming: one new observation arrives</h2>
    <p><code>laplace</code> is online. A new observation costs a single state update
      whose cost does not depend on how much history preceded it. A foundation model
      carries no state, so it re-runs its whole forward pass over a shifted window
      every time. This is the regime a live deployment runs in.</p>
    <table class="perf">
      <tr><th>model</th><th>ms per observation</th><th>vs laplace (Rust) k=1</th></tr>
{ratio_rows}
    </table>

    <h2>Batch: one forecast for a series never seen before</h2>
    <p>This is the benchmark protocol, and it is <em>laplace at its worst</em>: it must
      consume the whole history to warm up, while a foundation model amortises a batched
      forward pass across many series. Best batch size shown per model.</p>
    <table class="perf">
      <tr><th>model</th><th>ms per series</th><th>regime</th></tr>
{cold_rows}
    </table>

    <h2>Every measurement</h2>
    <table class="perf">
      <tr><th>model</th><th>regime</th><th>ms</th><th>note</th></tr>
{chr(10).join(tr(r) for r in rows)}
    </table>

    <h2>Caveats</h2>
    <ul class="caveats">
      <li><strong>CPU only, {meta['torch_threads']} torch thread.</strong> A GPU changes the
        foundation-model numbers substantially and does not change laplace's.</li>
      <li><strong>The two regimes disagree, and neither is wrong.</strong> Batched, a
        foundation model can be cheaper per series than laplace replaying a history.
        Streaming, laplace is orders of magnitude cheaper. Which number applies depends
        entirely on whether you are scoring a benchmark or running a service.</li>
      <li><strong>Rust and Python differ by {py_rust:.0f}&times;</strong> (k=1, streaming,
        this run). Ratios here are against the Rust core (<code>skaters_fast</code>), which
        is what ships; the pure-Python reference is correspondingly slower.</li>
      <li><strong>Horizon costs laplace.</strong> Going from k=1 to k={H} costs it roughly
        an order of magnitude, because the multi-scale ensemble runs a full candidate pool
        per decimation stride per horizon.</li>
      <li><strong>Not size-ordered.</strong> The models differ in parameter count and in
        output mechanism (quantile heads versus sampled paths), so this ranks
        implementations as configured, not architectures in the abstract.</li>
      <li><strong>Dependencies are not in the table.</strong> laplace is pure Python (and
        JavaScript, and Rust) with no weights to download and runs in a browser; the
        foundation models need torch and hundreds of megabytes of weights. Size, dependencies
        and checkpoint bytes are measured on the <a href="/footprint.html">footprint page</a>.</li>
    </ul>

    <h2>Reproducing this</h2>
    <p>Every number on this page is generated, not typed. The script measures each
      model and writes both this page and the machine-readable results beside it, so
      re-running it refreshes the page and nothing here can drift from the data.</p>
<pre><code>PYTHONPATH=src:benchmarks python benchmarks/perf_compare.py</code></pre>
    <p class="links">
      <a href="https://github.com/microprediction/skaters/blob/main/benchmarks/perf_compare.py">perf_compare.py</a> &mdash; the measurement script
      &middot;
      <a href="https://github.com/microprediction/skaters/blob/main/benchmarks/perf_results.json">perf_results.json</a> &mdash; these numbers as data
    </p>
    <p>Knobs, as environment variables: <code>PERF_L</code> context length,
      <code>PERF_H</code> horizon, <code>PERF_N</code> series count,
      <code>TORCH_THREADS</code> core budget for the neural models. Each model is warmed
      up before timing and reported as the median of repeats.</p>

    <p class="stamp">Measured {meta['date']} on {meta['machine']}, Python
      {meta['python']}, skaters {meta['version']}+{meta['commit']}, context {meta['context']}
      points, horizon {meta['horizon']}, {meta['series']} series, median of repeats.</p>
  </main>

  <footer>
    <a href="https://github.com/microprediction/skaters">Source</a> &middot;
    Part of the <a href="https://repos.microprediction.org/">microprediction</a> family &middot;
    Authored by <a href="https://home.microprediction.org">Peter Cotton</a>.
  </footer>
</body>
</html>
"""


def main():
    meta = stamp()
    jp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perf_results.json")
    auto = [a for a in os.environ.get("PERF_ARMS_AUTO", "").split(",") if a]
    if auto:
        return run_arms_auto(auto)
    if PERF_ARMS:
        new = measure_arms(PERF_ARMS)
        prev = json.load(open(jp)) if os.path.exists(jp) else {"meta": meta, "rows": []}
        rows = [r for r in prev["rows"] if r.get("arm") not in PERF_ARMS] + new
        meta = dict(prev.get("meta", meta))
        meta.setdefault("arms", {}).update({a: stamp() for a in PERF_ARMS})
        json.dump({"meta": meta, "rows": rows}, open(jp, "w"), indent=1)
        return
    if PERF_ONLY:
        new = measure_only(PERF_ONLY)
        prefixes = GROUPS[PERF_ONLY]
        prev = json.load(open(jp)) if os.path.exists(jp) else {"meta": meta, "rows": []}
        kept = [r for r in prev["rows"] if not r["model"].startswith(prefixes)]
        rows = kept + new
        meta = dict(prev.get("meta", meta))
        meta.setdefault("groups", {})[PERF_ONLY] = stamp()
    else:
        rows = measure()
        prev = json.load(open(jp)) if os.path.exists(jp) else {"rows": [], "meta": {}}
        # the venv-bound groups are measured by their own runs: drop any row of
        # theirs this run produced (a load failure here is not a measurement)
        # and keep the group rows from the previous results file
        extra_prefixes = tuple(p for g in GROUPS.values() for p in g)
        rows = ([r for r in rows if not r["model"].startswith(extra_prefixes)]
                + [r for r in prev["rows"] if r["model"].startswith(extra_prefixes)])
        if prev.get("meta", {}).get("groups"):
            meta["groups"] = prev["meta"]["groups"]
    out = {"meta": meta, "rows": rows}
    with open(jp, "w") as fh:
        json.dump(out, fh, indent=1)
    hp = os.path.join(ROOT, "docs", "performance.html")
    with open(hp, "w") as fh:
        fh.write(render(rows, meta))
    print(f"[perf] {len(rows)} measurements -> {jp}")
    print(f"[perf] page -> {hp}")
    for r in rows:
        ms = "n/a" if r["ms"] != r["ms"] else f"{r['ms']:.4f}"
        print(f"   {r['model']:24s}{r['regime']:12s}{ms:>10}  {r['note']}")


if __name__ == "__main__":
    main()
