"""Week-long round-robin study driver (see preregistrations/2026-07-22-week-long-study.md).

Breadth-first, not depth-first: every ROUND advances every (model x corpus) cell
by a small equal increment, so the derived star maps / win-draw-loss matrix are
broad after round 1 and CONVERGE as rounds accrue, rather than one region
appearing at a time. Anytime property: useful and broad if stopped at any moment.

Each model runs in its OWN venv (deps conflict). The driver shells out to
run_arm.py per (model, corpus), which appends per-step rows to the ONE canonical
predictions.py store and skips already-covered (series, method) cells, so growing
the per-round cap deepens every cell uniformly and a restart resumes wherever
coverage is thinnest. No round redoes work.

Every COMMIT_EVERY rounds it regenerates the small derived summaries
(summarize_canonical.py) and commits them locally (never pushes). The large
per-step store under preds/ is gitignored and regenerable.

    # 7-day unattended run, CPU, bounded parallelism:
    caffeinate -i nohup .venv-sota/bin/python benchmarks/week_study.py \
        > benchmarks/_week.log 2>&1 &

Stop cleanly by creating benchmarks/preds/STOP. Env knobs below.
"""
from __future__ import annotations
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import fred  # noqa: E402  (stdlib only)
# Licence tokens for gated arms, from the gitignored .env when not already exported,
# so the gates below see them and every job inherits them.
fred.load_env_keys(("YHAT_MODELS_TOKEN", "TABPFN_TOKEN"))
PREDS = os.path.join(_HERE, os.environ.get("WEEK_PREDS", "preds"))
STOP = os.path.join(PREDS, "STOP")
ARM_H = os.environ.get("WEEK_H", "1")   # forecast horizon k (1 = canonical study).
# A multi-step run MUST use its own WEEK_PREDS dir: the k=1 cache is not
# horizon-keyed, so sharing the dir would corrupt it.
# WEEK_HS="1 2 3 5 8 13" runs a SWEEP of horizons round-robin, each into its own
# PREDS/h{k}/ subdir, so every k accumulates partial results that grow each round
# (never exhausting one horizon). Unset = single ARM_H at the flat path.
_HS = os.environ.get("WEEK_HS", "").split()
HORIZONS = [int(x) for x in _HS] if _HS else [int(ARM_H)]
MULTI_H = bool(_HS)
# WEEK_LEADS=K scores leads 1..K in ONE job per (model, corpus) (run_arm ARM_LEADS), into
# PREDS/h{j}/. Models in ONE_PASS run as their multi-lead arm "name(kK)": one K-step
# request per origin, which equals the per-lead arm exactly for these models (measured
# 2026-12-03, tests/test_multilead.py for the indexing). laplace and the classical models
# are not horizon-self-consistent or have no multi-lead arm, so they run per lead.
LEADS = int(os.environ.get("WEEK_LEADS", "0"))
ONE_PASS = {"Chronos-2", "Timestral-209M(q21)", "TimeH2O-v1(wide)", "TiRex(wide)"}
if LEADS and MULTI_H:
    raise SystemExit("set WEEK_LEADS or WEEK_HS, not both")

# ---- protocol (uniform across arms so scores are comparable) -------------------
CTX = os.environ.get("WEEK_CTX", "128")
TEST = os.environ.get("WEEK_TEST", "64")
DEVICE = os.environ.get("WEEK_DEVICE", "cpu")     # cpu is stable for a week; mps faster
CORPORA = os.environ.get("WEEK_CORPORA", "daily weekly monthly m4-hourly").split()

DURATION_DAYS = float(os.environ.get("WEEK_DAYS", "7"))
MAX_ROUNDS = int(os.environ.get("WEEK_MAX_ROUNDS", "0"))   # 0 = unbounded
START_ROUND = int(os.environ.get("WEEK_START_ROUND", "1"))  # resume a killed driver at the round it was on,
                                                           # so covered rounds are not re-walked and re-summarized
PAR = int(os.environ.get("WEEK_PAR", "4"))        # parallel (model,corpus) jobs
COMMIT_EVERY = int(os.environ.get("WEEK_COMMIT_EVERY", "1"))
BATCH_A = int(os.environ.get("WEEK_BATCH_A", "300"))   # Tier A series added / round
BATCH_C = int(os.environ.get("WEEK_BATCH_C", "40"))    # Tier C (slow) series / round
JOB_TIMEOUT = int(os.environ.get("WEEK_JOB_TIMEOUT", str(6 * 3600)))

_THREADS = os.environ.get("WEEK_THREADS", "4")    # per-job thread cap (avoid oversubscription)
_BASE_ENV = {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_ENABLE_MPS_FALLBACK": "1",
             "TIREX_NO_CUDA": "1", "TOKENIZERS_PARALLELISM": "false",
             "OMP_NUM_THREADS": _THREADS, "MKL_NUM_THREADS": _THREADS,
             "OPENBLAS_NUM_THREADS": _THREADS, "VECLIB_MAXIMUM_THREADS": _THREADS}

# ---- models: name -> (venv, tier, extra_env). Tier A = fast/big batch. ----------
# TabPFN is included only when TABPFN_TOKEN is set (one-time license acceptance).
MODELS = {
    "laplace":     (".venv-sota",      "A", {}),
    "Sundial":     (".venv-sundial",   "C", {}),
    "TiRex":       (".venv-tirex",     "C", {}),
    "flowstate":   (".venv-flowstate", "C", {}),
    "Chronos":     (".venv-chronos",   "C", {}),
    "TimesFM":     (".venv-timesfm",   "C", {}),
    "TimesFM3":    (".venv-timesfm3",  "C", {}),
    "TabPFN":      (".venv-tabpfn",    "C", {}),
    "NPTS":        (".venv-gluonts",   "C", {}),
    # arms first run by the per-study launchers now in benchmarks/deprecated/
    "Chronos-2":   (".venv-chronos",   "C", {}),
    "TiRex-2":     (".venv-tirex2",    "C", {}),
    "TiRex-2(wide)": (".venv-tirex2",  "C", {}),
    "TTM-R3":      (".venv-ttm3",      "C", {}),
    "TTM-R3(wide)": (".venv-ttm3",     "C", {}),
    "Moirai-2.0-small":       (".venv-moirai2", "C", {}),
    "Moirai-2.0-small(wide)": (".venv-moirai2", "C", {}),
    "TinyCast":       (".venv-tinycast", "C", {}),
    "TinyCast(flip)": (".venv-tinycast", "C", {}),
    "TinyCast(wide)": (".venv-tinycast", "C", {}),
    **{f"Toto2-{s}{w}": (".venv-toto2", "C", {})
       for s in ("4m", "22m", "313m", "1B", "2.5B") for w in ("", "(wide)")},
    **{f"Simons-{s}{w}": (".venv-simons", "C", {})
       for s in ("25M", "60M", "178M", "297M") for w in ("", "(wide)")},
    "iAmTime-base":       (".venv-iamtime", "C", {}),
    "TimeSSM-2.5M":       (".venv-timessm", "C", {}),
    "TimeSSM-2.5M(wide)": (".venv-timessm", "C", {}),
    "Hirondel-7M":        (".venv-hirondel", "C", {}),
    "Hirondel-7M(wide)":  (".venv-hirondel", "C", {}),
    "ci-proto":       (".venv-ciproto", "C", {}),
    "ci-proto(wide)": (".venv-ciproto", "C", {}),
    "CSP":         (".venv-csp",       "C", {}),
    "Tafsut-base":       (".venv-tafsut", "C", {}),
    "Tafsut-base(wide)": (".venv-tafsut", "C", {}),
    # gated (see enabled_models): joins once the licence token or the weights are present (PR #418)
    "ChakraTS-OS-10M":      (".venv-chakrats", "C", {"YHATMODELS_NO_BROWSER": "1"}),
    "ChakraTS-OS-10M(q21)": (".venv-chakrats", "C", {"YHATMODELS_NO_BROWSER": "1"}),
    "EXAONE-Finance-1.0":      (".venv-exaone", "C", {}),
    "EXAONE-Finance-1.0(q21)": (".venv-exaone", "C", {}),
    "CiscoTSM-1.5(q15)":       (".venv-cisco", "C", {}),
    "Bantham-1.2M(q11)":       (".venv-bantham", "C", {}),
    "Bantham-4.7M(q11)":       (".venv-bantham", "C", {}),
    "Chronos-3-base(q103)":    (".venv-chronos3", "C", {}),
    "Chronos-3-small(q103)":   (".venv-chronos3", "C", {}),
    "Chronos-3-large(q103)":   (".venv-chronos3", "C", {}),
    "Chronos-3-mini(q103)":    (".venv-chronos3", "C", {}),
    "Chronos-3-tiny(q103)":    (".venv-chronos3", "C", {}),
    # native-density arms: the model's own density at the realised value (foundationalprediction #32, #33, #41)
    "Moirai-1.0-R-small(native)": (".venv-moirai2", "C", {}),
    "Moirai-1.1-R-small(native)": (".venv-moirai2", "C", {}),
    "Moirai-MoE-small(native)":   (".venv-moirai2", "C", {}),
    "Lag-Llama(native)":          (".venv-lagllama", "C", {}),        # foundationalprediction #31
    "Toto-Open-Base-1.0(native)": (".venv-toto1", "C", {}),           # foundationalprediction #35
    "PathFM-300M":             (".venv-pathfm", "C", {}),
    "PathFM-300M(q21)":        (".venv-pathfm", "C", {}),
    "PatchTST-FM-r2(q99)":  (".venv-patchtstfm", "C", {}),
    "PatchTST-FM-r2":       (".venv-patchtstfm", "C", {}),
    "PatchTST-FM-r2(wide)": (".venv-patchtstfm", "C", {}),
    "Tabby-Pretrain(q99)":  (".venv-tabby", "C", {}),
    "Tabby-Pretrain":       (".venv-tabby", "C", {}),
    "Tabby-Pretrain(wide)": (".venv-tabby", "C", {}),
    "Yug":       (".venv-yug", "C", {}),
    "Yug(wide)": (".venv-yug", "C", {}),
    "CITRAS-FM":       (".venv-citras", "C", {}),
    "CITRAS-FM(wide)": (".venv-citras", "C", {}),
    "TS-ICL(q99)":  (".venv-tsicl", "C", {}),
    "TS-ICL":       (".venv-tsicl", "C", {}),
    "TS-ICL(wide)": (".venv-tsicl", "C", {}),
    "TS-ICL-v2(q99)": (".venv-tsicl2", "C", {}),
    "Fit2Mix~lap":    (".venv-fit2mix", "C", {}),
    "Fit2Mix(point)": (".venv-fit2mix", "C", {}),
    "Fluxa-30K(wide)": (".venv-fluxa", "C", {}),
    "Fluxa-6K(wide)": (".venv-fluxa", "C", {}),
    "Fluxa-30K-QAT(wide)": (".venv-fluxa", "C", {}),
    "Fluxa-6K-QAT(wide)": (".venv-fluxa", "C", {}),
    "Kairos-50m":       (".venv-kairos", "C", {}),
    "Kairos-50m(wide)": (".venv-kairos", "C", {}),
    "Timer-S1":       (".venv-timers1", "C", {}),
    "Timer-S1(wide)": (".venv-timers1", "C", {}),
    "AutoARIMA":   (".venv-sota",      "C", {}),
    "AutoETS":     (".venv-sota",      "C", {}),
    "AutoTheta":   (".venv-sota",      "C", {}),
    "GARCH-t":     (".venv-sota",      "C", {}),
    # Svetunkov's smooth package (#411): ADAM, ES, CES, MSARIMA, each with automatic selection
    "smooth-AutoADAM":    (".venv-smooth", "C", {}),
    "smooth-ES":          (".venv-smooth", "C", {}),
    "smooth-AutoCES":     (".venv-smooth", "C", {}),
    "smooth-AutoMSARIMA": (".venv-smooth", "C", {}),
    # nearest-neighbour arms (2026-11-30): analogue mean candidate in the pool, gated pool leaves
    "laplace(+orbit)":        (".venv-sota", "C", {}),
    "laplace(apl)":           (".venv-sota", "C", {}),
    "laplace(+orbit+apl)":    (".venv-sota", "C", {}),
    "laplace(ppl24c)":        (".venv-sota", "C", {}),
    "laplace(+orbit+ppl24c)": (".venv-sota", "C", {}),
    # HAR scale transform, QLIKE vs squared-error fit (#414); alone and under laplace
    "HAR-qlike":        (".venv-sota", "C", {}),
    "HAR-mse":          (".venv-sota", "C", {}),
    "laplace(har)":     (".venv-sota", "C", {}),
    "laplace(har-mse)": (".venv-sota", "C", {}),
    # generous (3x bandwidth) reconstruction of the same quantile forecasts (#269)
    "Chronos(wide)":  (".venv-chronos",   "C", {}),
    "TimesFM(wide)":  (".venv-timesfm",   "C", {}),
    "TimesFM3(wide)": (".venv-timesfm3",  "C", {}),
    "TiRex(wide)":    (".venv-tirex",     "C", {}),
    "flowstate(wide)": (".venv-flowstate", "C", {}),
    # Timestral (#282): CPU checkpoints, pinned in arm_adapters.TIMESTRAL_REVISIONS
    "Timestral-5M":   (".venv-timestral", "C", {}),
    "Timestral-28M":  (".venv-timestral", "C", {}),
    "Timestral-123M": (".venv-timestral", "C", {}),
    "Timestral-209M": (".venv-timestral", "C", {}),
    "Timestral-5M(q21)":   (".venv-timestral", "C", {}),
    "Timestral-28M(q21)":  (".venv-timestral", "C", {}),
    "Timestral-123M(q21)": (".venv-timestral", "C", {}),
    "Timestral-209M(q21)": (".venv-timestral", "C", {}),
    "t0-gamma(q21)":     (".venv-t0", "C", {}),
    "t0-gamma":          (".venv-t0", "C", {}),
    "t0-gamma(q21+sym)": (".venv-t0", "C", {}),
    "TimeH2O-v1": (".venv-timeh2o", "C", {}),
    "TimeH2O-v1(wide)": (".venv-timeh2o", "C", {}),
    # the same models fed the level series instead of the changes (2026-11-30)
    "TimeH2O-v1(levels)":      (".venv-timeh2o", "C", {}),
    "TimeH2O-v1(levels+wide)": (".venv-timeh2o", "C", {}),
    "Chronos-2(levels)":       (".venv-chronos", "C", {}),
    "TimeH2O-v1-tiny": (".venv-timeh2o", "C", {}),
    "TimeH2O-v1-tiny(wide)": (".venv-timeh2o", "C", {}),
    # sandwiches on the fair bases
    "Timestral-209M(q21)+lap": (".venv-timestral", "C", {}),
    "Timestral-209M(q21)~lap": (".venv-timestral", "C", {}),
    "Timestral-209M(q21)@lap": (".venv-timestral", "C", {}),
    "Timestral-209M(q21)&lap": (".venv-timestral", "C", {}),
    "t0-gamma(q21)+lap": (".venv-t0", "C", {}),
    "t0-gamma(q21)~lap": (".venv-t0", "C", {}),
    "t0-gamma(q21)@lap": (".venv-t0", "C", {}),
    "t0-gamma(q21)&lap": (".venv-t0", "C", {}),
    "TimesFM3(wide)+lap": (".venv-timesfm3", "C", {}),
    "TimesFM3(wide)~lap": (".venv-timesfm3", "C", {}),
    "TimesFM3(wide)@lap": (".venv-timesfm3", "C", {}),
    "TimesFM3(wide)&lap": (".venv-timesfm3", "C", {}),
    "TimesFM(wide)+lap": (".venv-timesfm", "C", {}),
    "TimesFM(wide)~lap": (".venv-timesfm", "C", {}),
    "TimesFM(wide)@lap": (".venv-timesfm", "C", {}),
    "TimesFM(wide)&lap": (".venv-timesfm", "C", {}),
    "TiRex(wide)+lap": (".venv-tirex", "C", {}),
    "TiRex(wide)~lap": (".venv-tirex", "C", {}),
    "TiRex(wide)@lap": (".venv-tirex", "C", {}),
    "TiRex(wide)&lap": (".venv-tirex", "C", {}),
    "Chronos(wide)+lap": (".venv-chronos", "C", {}),
    "Chronos(wide)~lap": (".venv-chronos", "C", {}),
    "Chronos(wide)@lap": (".venv-chronos", "C", {}),
    "Chronos(wide)&lap": (".venv-chronos", "C", {}),
    "Kumo-large-reg(q21)": (".venv-kumo", "C", {}),
    "Kumo-large-reg(q99)": (".venv-kumo", "C", {}),
    "Kumo-small-reg(q21)": (".venv-kumo", "C", {}),
    "Kumo-small-reg(q99)": (".venv-kumo", "C", {}),
    "Kumo-large-clf8": (".venv-kumo", "C", {}),
    "Kumo-small-clf8": (".venv-kumo", "C", {}),
    # laplace-calibrated sandwiches (quantile-averaged with laplace, own venv):
    "TimesFM+lap": (".venv-timesfm",   "C", {}),
    "TimesFM3+lap": (".venv-timesfm3", "C", {}),
    "TiRex+lap":   (".venv-tirex",     "C", {}),
    "Chronos+lap": (".venv-chronos",   "C", {}),
    # adaptive residual sandwiches (FM location + laplace conditional scale):
    "TimesFM~lap": (".venv-timesfm",   "C", {}),
    "TimesFM3~lap": (".venv-timesfm3", "C", {}),
    "TiRex~lap":   (".venv-tirex",     "C", {}),
    "Chronos~lap": (".venv-chronos",   "C", {}),
    # PIT recalibration (keep FM shape, fix calibration in z-space):
    "TimesFM@lap": (".venv-timesfm",   "C", {}),
    "TimesFM3@lap": (".venv-timesfm3", "C", {}),
    "TiRex@lap":   (".venv-tirex",     "C", {}),
    "Chronos@lap": (".venv-chronos",   "C", {}),
    # never-worse portfolio: laplace + PIT-recalibrated FM (distribution-level):
    "TimesFM&lap": (".venv-timesfm",   "C", {}),
    "TimesFM3&lap": (".venv-timesfm3", "C", {}),
    "TiRex&lap":   (".venv-tirex",     "C", {}),
    "Chronos&lap": (".venv-chronos",   "C", {}),
}
# time-series conformal wrappers on foundation models (conformal_arms.FM_BASES): each
# runs in its base model's venv; the base's forecasts are cached in preds/_cf_base so
# the four wrappers of one base share a single run
for _b in ("Chronos-3-base(q103)", "TimeH2O-v1(wide)", "Timestral-209M(q21)", "Toto2-2.5B(wide)", "Chronos-2"):
    for _m in ("roll", "nexcp", "aci", "pid"):
        MODELS[f"{_b}+{_m}"] = MODELS[_b]


def enabled_models():
    only = {m for m in os.environ.get("WEEK_MODELS", "").split(",") if m}
    out = {}
    for name, (venv, tier, extra) in MODELS.items():
        if only and name not in only:
            continue
        if not os.path.isdir(os.path.join(_ROOT, venv)):
            continue
        if name == "TabPFN" and not os.environ.get("TABPFN_TOKEN"):
            continue            # gated: skip until the token is provided
        if name.startswith("ChakraTS") and not (
                os.environ.get("YHAT_MODELS_TOKEN")
                or os.path.exists(os.path.expanduser("~/.cache/yhatmodels/token"))
                or glob.glob(os.path.expanduser(
                    "~/.cache/huggingface/hub/models--yhatlabs--ChakraTS-OS-10M/snapshots/*/model.safetensors"))):
            continue            # gated: a licence acceptance with a yhatlabs.com account, the user's to do
        out[name] = (venv, tier, extra)
    return out


def job(name, venv, tier, extra, corpus, cap, k=None):
    """Run one (model, corpus[, horizon]) increment as a subprocess."""
    if k is None:
        k = int(ARM_H)
    method = name
    if LEADS:
        out = os.path.join(PREDS, "h{h}", f"{name}__{corpus}.csv")    # run_arm fills {h}
        if name in ONE_PASS:
            method = f"{name}(k{LEADS})"
    elif MULTI_H:
        hdir = os.path.join(PREDS, f"h{k}")
        os.makedirs(hdir, exist_ok=True)
        out = os.path.join(hdir, f"{name}__{corpus}.csv")
    else:
        out = os.path.join(PREDS, f"{name}__{corpus}.csv")
    env = dict(os.environ)
    env.update(_BASE_ENV)
    env.update(extra)
    env.update({
        "PYTHONPATH": f"{os.path.join(_ROOT, 'src')}:{_HERE}",
        "ARM_METHODS": method, "ARM_CORPUS": corpus, "PRED_OUT": out,
        "ARM_H": str(k),
        "ARM_MAX": str(cap), "FM_CTX": CTX, "FM_TEST": TEST, "FM_DEVICE": DEVICE,
    })
    if LEADS:
        env["ARM_LEADS"] = str(LEADS)
    if name == "TabPFN" and os.environ.get("TABPFN_TOKEN"):
        env["TABPFN_TOKEN"] = os.environ["TABPFN_TOKEN"]
    py = os.path.join(_ROOT, venv, "bin", "python")
    t0 = time.time()
    try:
        r = subprocess.run([py, "-u", os.path.join(_HERE, "run_arm.py")],
                           env=env, timeout=JOB_TIMEOUT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        tail = r.stdout.decode(errors="replace").strip().splitlines()[-1:] or [""]
        return f"{name}/{corpus} cap={cap} rc={r.returncode} {time.time()-t0:.0f}s | {tail[0]}"
    except subprocess.TimeoutExpired:
        return f"{name}/{corpus} cap={cap} TIMEOUT after {JOB_TIMEOUT}s"
    except Exception as e:                                    # noqa: BLE001
        return f"{name}/{corpus} cap={cap} ERROR {e}"


def commit_summaries(rnd):
    """Regenerate the small derived summaries and commit locally (never push)."""
    py = os.path.join(_ROOT, ".venv-sota", "bin", "python")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{os.path.join(_ROOT, 'src')}:{_HERE}"
    subprocess.run([py, os.path.join(_HERE, "summarize_canonical.py")],
                   env=env, cwd=_ROOT)
    subprocess.run(["git", "add", "benchmarks/canonical_summary_vs_laplace.csv",
                    "benchmarks/canonical_summary_coverage.csv"], cwd=_ROOT)
    subprocess.run(["git", "commit", "-q", "-m",
                    f"week-study: derived summaries after round {rnd}"], cwd=_ROOT)


def main():
    os.makedirs(PREDS, exist_ok=True)
    models = enabled_models()
    print(f"[week] models={list(models)} corpora={CORPORA} CTX={CTX} TEST={TEST} "
          f"device={DEVICE} par={PAR} days={DURATION_DAYS}", flush=True)
    t_end = time.time() + DURATION_DAYS * 86400
    rnd = START_ROUND - 1
    while time.time() < t_end and not os.path.exists(STOP):
        if MAX_ROUNDS and rnd >= MAX_ROUNDS:
            break
        rnd += 1
        jobs = []
        for k in HORIZONS:
            for name, (venv, tier, extra) in models.items():
                cap = rnd * (BATCH_A if tier == "A" else BATCH_C)
                for corpus in CORPORA:
                    jobs.append((name, venv, tier, extra, corpus, cap, k))
        print(f"\n[week] === round {rnd} : {len(jobs)} jobs "
              f"(horizons {HORIZONS}) ===", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=PAR) as ex:
            futs = [ex.submit(job, *j) for j in jobs]
            for f in as_completed(futs):
                print("   " + f.result(), flush=True)
                if os.path.exists(STOP):
                    print("[week] STOP file seen; finishing round", flush=True)
        print(f"[week] round {rnd} done in {time.time()-t0:.0f}s", flush=True)
        if rnd % COMMIT_EVERY == 0:
            try:
                commit_summaries(rnd)
            except Exception as e:                            # noqa: BLE001
                print(f"[week] summarize/commit failed: {e}", flush=True)
    print(f"[week] exiting after {rnd} rounds "
          f"({'STOP' if os.path.exists(STOP) else 'duration'})", flush=True)


if __name__ == "__main__":
    main()
