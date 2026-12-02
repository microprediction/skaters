"""Derive the small, committable summaries from the canonical per-step store.

A mean of log-likelihood or CRPS ACROSS heterogeneous series is not an estimate
of anything: a few near-constant series (where laplace's lattice scores many
nats) dominate it, and raw-unit CRPS is swamped by a few huge-magnitude series.
So this reports only PAIRED or SCALE-FREE aggregates, all relative to laplace on
the series both cover:

  canonical_summary_vs_laplace.csv
      study, model, n_series, win, draw, loss,          # DM win/draw/loss (per series)
      med_dLL, q25_dLL, q75_dLL,                         # per-series ΔLL = model - laplace
      med_crps_ratio                                     # per-series CRPS_model / CRPS_laplace

  canonical_summary_coverage.csv
      study, method, n_steps, cov_central90, cal_median  # calibration from stored quantiles

`study` is the stratum tag (frequency:regime). Win/draw/loss is per-series
Diebold-Mariano (HAC SE, draw band). ΔLL is differenced per series so each
series' intrinsic difficulty cancels; the MEDIAN (not mean) is reported so no
single series dominates. CRPS is a per-series ratio (scale-free). Coverage is
pooled over steps (each step a Bernoulli), the one honest absolute number.
Everything derives from the one store, cheap to re-run as rounds accrue.
"""
from __future__ import annotations
import collections
import csv
import glob
import os

import numpy as np

import predictions as P

_HERE = os.path.dirname(os.path.abspath(__file__))
# CANON_PREDS lets the multi-horizon study summarize its own preds tree, and
# CANON_SUFFIX names the output (e.g. "_h4") so it does not clobber the k=1 files.
PREDS = os.environ.get("CANON_PREDS", os.path.join(_HERE, "preds"))
SUFFIX = os.environ.get("CANON_SUFFIX", "")
# CANON_BASELINE pairs every model against another arm instead (e.g. cps for the
# #250 cpsz-vs-cps gap, lap_grid for the matched conformalization pair). The
# output files carry the baseline name so they never overwrite the laplace ones.
BASELINE = os.environ.get("CANON_BASELINE", "laplace")
# CANON_PER_SERIES=1 also writes the per-series verdicts behind the summary
# (canonical_per_series.csv: study, series, model, verdict, dLL, crps ratio,
# central-90 hits and steps), so a page can re-aggregate any subset of series
# without a second scorer. CANON_PER_SERIES_MODELS limits it to a comma list.
PER_SERIES = os.environ.get("CANON_PER_SERIES", "") == "1"
PER_SERIES_MODELS = {m for m in os.environ.get("CANON_PER_SERIES_MODELS", "").split(",") if m}
# CANON_PAIRS=<comma list of models> writes canonical_pairs.csv: for every
# unordered pair of the listed models and every series both scored, the same
# per-series Diebold-Mariano verdict and log-score gap the summary uses for
# model vs laplace, so a page can let the reader choose the reference model.
PAIRS = [m for m in os.environ.get("CANON_PAIRS", "").split(",") if m]
if BASELINE != "laplace":
    SUFFIX = f"{SUFFIX}_vs_{BASELINE}"
# CANON_MIN_DISTINCT=n drops a series unless its scored outcomes take at least n
# distinct values. A dead series (every change in the test window exactly zero)
# is not a forecasting problem: its log score only measures how sharply a method
# spikes at zero. 14% of the weekly corpus is like that (425 of 3,013 test
# windows are all zero). The rule reads the outcomes y from the store, so it is
# the same for every method and needs nothing but the store. Default 3 (since
# 2026-12-01); CANON_MIN_DISTINCT=0 reproduces the summaries committed before then.
MIN_DISTINCT = int(os.environ.get("CANON_MIN_DISTINCT", "3"))
_COLS = ("y", "q05", "q50", "q95", "logpdf", "crps")


def drop_dead_series(store):
    """Remove every method's rows for series whose outcomes take fewer than
    MIN_DISTINCT distinct values. Returns {study: number of series dropped}."""
    distinct = {}
    for (study, series, _), d in store.items():
        y = d["y"][np.isfinite(d["y"])]
        distinct[(study, series)] = max(distinct.get((study, series), 0), len(np.unique(y)))
    dead = {k for k, n in distinct.items() if n < MIN_DISTINCT}
    for k in [k for k in store if (k[0], k[1]) in dead]:
        del store[k]
    out = collections.Counter(study for study, _ in dead)
    return dict(out)


class _Rows:
    """One (study, series, method) cell: a float array with a column per name in
    _COLS, read as d["logpdf"]. One object and one array per cell keeps the whole
    store near 50 bytes a row; a dict of Python lists took about ten times that
    and pushed a 43 GB store past 200 GB of memory."""
    __slots__ = ("a",)
    _IX = None

    def __init__(self, a):
        self.a = a

    def __getitem__(self, c):
        return self.a[:, _Rows._IX[c]]


def load_all():
    """{(study, series, method): cell} across all shard files, rows kept in file
    (step) order so per-series arrays align across methods. A (study, series,
    method, step) scored twice counts once, the first occurrence in sorted file
    order. CANON_LOADER=csv selects the original row-by-row loader, which gives
    the same store and is kept to check this one against."""
    if os.environ.get("CANON_LOADER", "") == "csv":
        return _load_all_csv()
    try:
        import pandas as pd
    except ImportError:
        return _load_all_csv()
    _Rows._IX = {c: i for i, c in enumerate(_COLS)}
    keys = ("study", "series", "method")
    chunks, seen, step_code = {}, {}, {}      # seen[k]: the cell's step codes as bytes (128 bytes for 64 steps)
    for path in sorted(glob.glob(os.path.join(PREDS, "*__*.csv"))):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False,
                             usecols=lambda c: c in keys or c == "step" or c in _COLS)
        except pd.errors.EmptyDataError:
            continue
        if not len(df):
            continue
        num = np.full((len(df), len(_COLS)), np.nan)
        for i, c in enumerate(_COLS):
            if c in df.columns:
                col = df[c].to_numpy()
                # "" and "nan" are missing, anything else is float(v), as in the csv loader
                num[:, i] = pd.to_numeric(pd.Series(col).where((col != "") & (col != "nan")), errors="raise").to_numpy(float)
        st, se, me = (df[k].to_numpy() for k in keys)
        if "step" in df.columns:
            local, uniq = pd.factorize(df["step"].to_numpy())
        else:
            local, uniq = np.zeros(len(df), dtype=np.int64), np.array([""], dtype=object)
        code = np.array([step_code.setdefault(u, len(step_code)) for u in uniq], dtype=np.uint32)[local]
        del df
        brk = np.flatnonzero((st[1:] != st[:-1]) | (se[1:] != se[:-1]) | (me[1:] != me[:-1])) + 1
        starts = np.concatenate([[0], brk])
        ends = np.concatenate([brk, [len(st)]])
        for a, b in zip(starts.tolist(), ends.tolist()):
            k = (st[a], se[a], me[a])
            c = code[a:b]
            if k not in seen and len(set(c.tolist())) == b - a:
                seen[k] = c.tobytes()
                chunks[k] = [num[a:b].copy()]
                continue
            had = set(np.frombuffer(seen[k], dtype=np.uint32).tolist()) if k in seen else set()
            keep, new = [], []
            for j, s in enumerate(c.tolist()):
                if s not in had:
                    had.add(s)
                    keep.append(a + j)
                    new.append(s)
            if keep:
                seen[k] = seen.get(k, b"") + np.asarray(new, dtype=np.uint32).tobytes()
                chunks.setdefault(k, []).append(num[keep])
    del seen
    store = {}
    for k in list(chunks):                    # first-seen order, as the csv loader's dict has
        v = chunks.pop(k)
        store[k] = _Rows(v[0] if len(v) == 1 else np.concatenate(v))
    return store


def _load_all_csv():
    """The original loader: one Python float per value. Correct, and far too large
    for the full store; kept as the reference for load_all()."""
    store = collections.defaultdict(lambda: {c: [] for c in _COLS})
    seen_steps = set()      # a (study, series, method, step) scored twice counts once
    for path in sorted(glob.glob(os.path.join(PREDS, "*__*.csv"))):
        with open(path) as fh:
            for r in csv.DictReader(fh):
                k = (r["study"], r["series"], r["method"])
                sk = k + (r.get("step", ""),)
                if sk in seen_steps:
                    continue
                seen_steps.add(sk)
                for c in _COLS:
                    v = r.get(c, "")
                    store[k][c].append(float(v) if v not in ("", "nan") else np.nan)
    for d in store.values():
        for c in d:
            d[c] = np.asarray(d[c], float)
    return store


def _series_mean(a, floor=None):
    a = np.asarray(a, float)
    if floor is not None:
        a = np.maximum(a, floor)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def main():
    store = load_all()
    if MIN_DISTINCT > 0 and store:
        dropped = drop_dead_series(store)
        print(f"[summarize] CANON_MIN_DISTINCT={MIN_DISTINCT}: dropped series with fewer distinct outcomes: "
              f"{dict(sorted(dropped.items()))}", flush=True)
    if not store:
        print("[summarize] no per-step data yet under preds/", flush=True)
        return
    studies = sorted({s for (s, _, _) in store})
    methods = sorted({m for (_, _, m) in store})

    # ---- paired, scale-free comparison of each model vs laplace ----
    ps_fh = open(os.path.join(_HERE, f"canonical_per_series{SUFFIX}.csv"), "w", newline="") if PER_SERIES else None
    ps = csv.writer(ps_fh) if ps_fh else None
    if ps:
        ps.writerow(["study", "series", "model", "verdict", "dLL", "crps_ratio", "in90", "n_steps"])

    def _hits(d):
        y, lo, hi = (np.asarray(d[c], float) for c in ("y", "q05", "q95"))
        ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
        return int(np.sum((y >= lo) & (y <= hi) & ok)), int(np.sum(ok))

    with open(os.path.join(_HERE, f"canonical_summary_vs_laplace{SUFFIX}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["study", "model", "n_series", "win", "draw", "loss",
                    "med_dLL", "q25_dLL", "q75_dLL", "med_crps_ratio"])
        for study in studies:
            by = collections.defaultdict(set)
            for (st, s, m) in store:
                if st == study:
                    by[m].add(s)
            base = by.get(BASELINE, set())
            for m in methods:
                if m == BASELINE:
                    continue
                # a series still being written by a running fleet can be partial:
                # pair only series whose step counts agree
                common = sorted(s_ for s_ in base & by.get(m, set())
                                if len(store[(study, s_, m)]["logpdf"]) == len(store[(study, s_, BASELINE)]["logpdf"]))
                if not common:
                    continue
                rec = {"win": 0, "draw": 0, "loss": 0}
                dlls, ratios = [], []
                for s in common:
                    dm = store[(study, s, m)]
                    bl = store[(study, s, BASELINE)]
                    v, *_ = P.dm_contest(dm["logpdf"], bl["logpdf"])
                    rec["win" if v == "A" else "loss" if v == "B" else "draw"] += 1
                    dll = (_series_mean(dm["logpdf"], -20.0)
                           - _series_mean(bl["logpdf"], -20.0))
                    dlls.append(dll)
                    cb = _series_mean(bl["crps"])
                    cm = _series_mean(dm["crps"])
                    ratio = None
                    if cb and np.isfinite(cb) and cb > 0 and np.isfinite(cm):
                        ratio = cm / cb
                        ratios.append(ratio)
                    if ps and (not PER_SERIES_MODELS or m in PER_SERIES_MODELS):
                        h, n = _hits(dm)
                        ps.writerow([study, s, m, "W" if v == "A" else "L" if v == "B" else "D",
                                     f"{dll:.4f}", "" if ratio is None else f"{ratio:.4f}", h, n])
                dlls = np.asarray(dlls, float)
                w.writerow([study, m, len(common), rec["win"], rec["draw"], rec["loss"],
                            f"{np.nanmedian(dlls):.4f}",
                            f"{np.nanpercentile(dlls, 25):.4f}",
                            f"{np.nanpercentile(dlls, 75):.4f}",
                            f"{np.nanmedian(ratios):.4f}" if ratios else ""])

    if PAIRS:
        with open(os.path.join(_HERE, f"canonical_pairs{SUFFIX}.csv"), "w", newline="") as pf:
            pw = csv.writer(pf)
            pw.writerow(["study", "series", "a", "b", "verdict", "dLL", "crps_ratio"])
            for study in studies:
                have = collections.defaultdict(set)
                for (st, s_, m) in store:
                    if st == study and m in PAIRS:
                        have[m].add(s_)
                for i, a in enumerate(PAIRS):
                    for b in PAIRS[i + 1:]:
                        for s_ in sorted(have[a] & have[b]):
                            da, db = store[(study, s_, a)], store[(study, s_, b)]
                            if len(da["logpdf"]) != len(db["logpdf"]):
                                continue
                            v, *_ = P.dm_contest(da["logpdf"], db["logpdf"])
                            dll = _series_mean(da["logpdf"], -20.0) - _series_mean(db["logpdf"], -20.0)
                            ca, cb = _series_mean(da["crps"]), _series_mean(db["crps"])
                            r = ca / cb if (cb and np.isfinite(cb) and cb > 0 and np.isfinite(ca)) else None
                            pw.writerow([study, s_, a, b, "W" if v == "A" else "L" if v == "B" else "D",
                                         f"{dll:.4f}", "" if r is None else f"{r:.4f}"])
            print(f"[summarize] pairs over {len(PAIRS)} models written", flush=True)

    if ps:
        # the baseline's own coverage per series, for re-aggregating its row
        for (st, s, m), d in store.items():
            if m == BASELINE:
                h, n = _hits(d)
                ps.writerow([st, s, BASELINE, "base", "0", "1", h, n])
        ps_fh.close()

    # ---- calibration: interval coverage from the stored quantiles ----
    with open(os.path.join(_HERE, f"canonical_summary_coverage{SUFFIX}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["study", "method", "n_steps", "cov_central90", "cal_median"])
        cells = {}                      # (study, method) -> [d, ...], one pass over the store
        for (st, s, mm), d in store.items():
            cells.setdefault((st, mm), []).append(d)
        for study in studies:
            for m in methods:
                ds = cells.get((study, m), [])
                ys = [d["y"] for d in ds]; q05s = [d["q05"] for d in ds]
                q50s = [d["q50"] for d in ds]; q95s = [d["q95"] for d in ds]
                if not ys:
                    continue
                y = np.concatenate(ys); q05 = np.concatenate(q05s)
                q50 = np.concatenate(q50s); q95 = np.concatenate(q95s)
                ok = np.isfinite(y) & np.isfinite(q05) & np.isfinite(q95) & np.isfinite(q50)
                n = int(ok.sum())
                if not n:
                    continue
                cov = float(np.mean((y[ok] >= q05[ok]) & (y[ok] <= q95[ok])))
                cal = float(np.mean(y[ok] <= q50[ok]))
                w.writerow([study, m, n, f"{cov:.4f}", f"{cal:.4f}"])

    # ---- real minus null, paired per series (CANON_CROSS="perm-daily:econ=daily:econ") ----
    # A null study's series are "<arm>:<sid>" copies of the real study's <sid>. Each
    # model's dLL vs the baseline is differenced across the pair, so whatever the
    # null keeps (marginal shape, lattice, scale) cancels and what is left is the
    # part of the gap that needs the series' temporal order.
    cross = os.environ.get("CANON_CROSS", "")
    if cross:
        null_st, real_st = cross.split("=")
        with open(os.path.join(_HERE, f"canonical_summary_cross{SUFFIX}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["null_study", "real_study", "model", "n_series",
                        "med_ddLL", "q25_ddLL", "q75_ddLL"])
            for m in methods:
                if m == BASELINE:
                    continue
                dd = []
                for (st, s, mm) in store:
                    if st != null_st or mm != m or (st, s, BASELINE) not in store:
                        continue
                    sid = s.split(":", 1)[1]
                    if (real_st, sid, m) not in store or (real_st, sid, BASELINE) not in store:
                        continue
                    d_null = (_series_mean(store[(st, s, m)]["logpdf"], -20.0)
                              - _series_mean(store[(st, s, BASELINE)]["logpdf"], -20.0))
                    d_real = (_series_mean(store[(real_st, sid, m)]["logpdf"], -20.0)
                              - _series_mean(store[(real_st, sid, BASELINE)]["logpdf"], -20.0))
                    dd.append(d_real - d_null)
                if dd:
                    dd = np.asarray(dd, float)
                    w.writerow([null_st, real_st, m, len(dd), f"{np.nanmedian(dd):.4f}",
                                f"{np.nanpercentile(dd, 25):.4f}", f"{np.nanpercentile(dd, 75):.4f}"])

    print(f"[summarize] {len(store)} (study,series,method) cells; "
          f"studies={studies}; methods={methods}", flush=True)


if __name__ == "__main__":
    main()
