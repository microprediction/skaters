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
import functools
import glob
import hashlib
import json
import os
import re

import numpy as np

import predictions as P

_HERE = os.path.dirname(os.path.abspath(__file__))
# CANON_PREDS lets the multi-horizon study summarize its own preds tree, and
# CANON_SUFFIX names the output (e.g. "_h4") so it does not clobber the k=1 files.
PREDS = os.environ.get("CANON_PREDS", os.path.join(_HERE, "preds"))
SUFFIX = os.environ.get("CANON_SUFFIX", "")
# CANON_OUT writes the tables somewhere other than this directory (the tests use it).
OUT = os.environ.get("CANON_OUT", _HERE)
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
# CANON_PAIR_REFS=<comma list> keeps only the pairs with at least one model in the
# list (the models a page offers as reference), so the file grows with
# len(PAIRS) * len(REFS) rather than len(PAIRS) squared. Unset: every pair.
PAIR_REFS = {m for m in os.environ.get("CANON_PAIR_REFS", "").split(",") if m}
# With CANON_PAIR_REFS set, a conformal wrapper ("<base>+roll|nexcp|aci|pid") is paired
# only with its own base and with laplace: those are the comparisons it exists for.
_WRAP_SUFFIXES = ("+roll", "+nexcp", "+aci", "+pid")


def _wrapper_base(m):
    for s in _WRAP_SUFFIXES:
        if m.endswith(s):
            return m[:-len(s)]
    return None


def _pair_wanted(a, b):
    if not PAIR_REFS:
        return True
    for w, other in ((a, b), (b, a)):
        base = _wrapper_base(w)
        if base is not None:
            return other in (base, "laplace")
    return a in PAIR_REFS or b in PAIR_REFS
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
# CANON_WEIGHTS="w1,...,wK" scores a lead study (week_study WEEK_LEADS=K): CANON_PREDS
# holds h1..hK, one store per lead, every lead j row i forecasting the same target i.
# Each step's score is the weighted sum over leads, sum_j w_j * logpdf_j (each floored
# at -20 as everywhere here), and likewise for CRPS and central-90 coverage. Win/draw/
# loss is the same Diebold-Mariano test on that weighted per-step score, and dLL the
# difference of its means. The weights are renormalised to sum to one. Methods named
# "<arm>(kN)" (one N-step request per origin) are reported as <arm>; the baseline is
# scored per lead. Writes the usual two tables, so name them with CANON_SUFFIX.
WEIGHTS = [float(x) for x in os.environ.get("CANON_WEIGHTS", "").split(",") if x.strip()]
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
    """The whole store in memory (CANON_LOADER=full or csv)."""
    return load_files(sorted(glob.glob(os.path.join(PREDS, "*__*.csv"))))


def load_files(paths, first=None):
    """{(study, series, method): cell} across the given shard files, rows kept in file
    (step) order so per-series arrays align across methods. A (study, series,
    method, step) scored twice counts once, the first occurrence in sorted file
    order. CANON_LOADER=csv selects the original row-by-row loader, which gives
    the same store and is kept to check this one against. `first`, if given, is
    filled with the index in `paths` of the file each cell first appears in."""
    if first is None:
        first = {}
    if os.environ.get("CANON_LOADER", "") == "csv":
        return _load_all_csv(paths, first)
    try:
        import pandas as pd
    except ImportError:
        return _load_all_csv(paths, first)
    _Rows._IX = {c: i for i, c in enumerate(_COLS)}
    keys = ("study", "series", "method")
    chunks, seen, step_code = {}, {}, {}      # seen[k]: the cell's step codes as bytes (128 bytes for 64 steps)
    for fi, path in enumerate(paths):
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
                first.setdefault(k, fi)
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
                first.setdefault(k, fi)
                seen[k] = seen.get(k, b"") + np.asarray(new, dtype=np.uint32).tobytes()
                chunks.setdefault(k, []).append(num[keep])
    del seen
    store = {}
    for k in list(chunks):                    # first-seen order, as the csv loader's dict has
        v = chunks.pop(k)
        store[k] = _Rows(v[0] if len(v) == 1 else np.concatenate(v))
    return store


def _load_all_csv(paths, first):
    """The original loader: one Python float per value. Correct, and far too large
    for the full store; kept as the reference for load_files()."""
    store = collections.defaultdict(lambda: {c: [] for c in _COLS})
    seen_steps = set()      # a (study, series, method, step) scored twice counts once
    for fi, path in enumerate(paths):
        with open(path) as fh:
            for r in csv.DictReader(fh):
                k = (r["study"], r["series"], r["method"])
                first.setdefault(k, fi)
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


def main_full():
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
    ps_fh = open(os.path.join(OUT, f"canonical_per_series{SUFFIX}.csv"), "w", newline="") if PER_SERIES else None
    ps = csv.writer(ps_fh) if ps_fh else None
    if ps:
        ps.writerow(["study", "series", "model", "verdict", "dLL", "crps_ratio", "in90", "n_steps"])

    def _hits(d):
        y, lo, hi = (np.asarray(d[c], float) for c in ("y", "q05", "q95"))
        ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
        return int(np.sum((y >= lo) & (y <= hi) & ok)), int(np.sum(ok))

    with open(os.path.join(OUT, f"canonical_summary_vs_laplace{SUFFIX}.csv"), "w", newline="") as fh:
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
        with open(os.path.join(OUT, f"canonical_pairs{SUFFIX}.csv"), "w", newline="") as pf:
            pw = csv.writer(pf)
            pw.writerow(["study", "series", "a", "b", "verdict", "dLL", "crps_ratio"])
            for study in studies:
                have = collections.defaultdict(set)
                for (st, s_, m) in store:
                    if st == study and m in PAIRS:
                        have[m].add(s_)
                for i, a in enumerate(PAIRS):
                    for b in PAIRS[i + 1:]:
                        if not _pair_wanted(a, b):
                            continue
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
    with open(os.path.join(OUT, f"canonical_summary_coverage{SUFFIX}.csv"), "w", newline="") as fh:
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
        with open(os.path.join(OUT, f"canonical_summary_cross{SUFFIX}.csv"), "w", newline="") as fh:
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


# ---------------------------------------------------------------------------
# Incremental mode, the default. The store is never held in memory. Files are
# grouped into units (the shards of one arm on one corpus); each unit is parsed
# on its own and reduced to a small cache: per cell the log scores, the mean
# scores, the coverage counts and the number of distinct outcomes. A unit is
# parsed again only when the size or modification time of one of its files
# changes. The tables are then assembled from the caches, and the
# CANON_MIN_DISTINCT rule is applied there, to every output including the
# pairs file. CANON_LOADER=full runs the original whole-store path, which
# writes the same bytes and is kept to check this one against.
CACHE = os.environ.get("CANON_CACHE", os.path.join(PREDS, "_summary_cache"))
JOBS = int(os.environ.get("CANON_JOBS", "4"))
_CACHE_VERSION = 1
_V = {"A": 1, "B": -1}
_VERDICT = {1: "W", -1: "L", 0: "D"}


def _unit_name(path):
    return re.sub(r"\.s\d+$", "", os.path.basename(path)[:-4])


def _sig(paths):
    rows = []
    for p in paths:
        st = os.stat(p)
        rows.append([os.path.basename(p), st.st_size, st.st_mtime_ns])
    return json.dumps([_CACHE_VERSION, rows])


def _cache_file(layer, name):
    return os.path.join(CACHE, layer, hashlib.sha1(name.encode()).hexdigest()[:20] + ".npz")


def _cached_sig(path):
    try:
        with np.load(path) as z:
            return str(z["sig"])
    except Exception:
        return None


def _save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _build_cells(job):
    """Parse one unit's files and cache what the tables need from each cell."""
    name, paths = job
    sig = _sig(paths)       # read before the files: one that grows meanwhile is stale next run
    out = _cache_file("cells", name)
    if _cached_sig(out) == sig:
        return name
    first = {}
    store = load_files(paths, first)
    keys = list(store)
    n = np.zeros(len(keys), np.int64)
    stats = np.zeros((len(keys), 6), np.int64)
    means = np.full((len(keys), 2), np.nan)
    lls = []
    for i, k in enumerate(keys):
        d = store[k]
        y, lo, md, hi = (np.asarray(d[c], float) for c in ("y", "q05", "q50", "q95"))
        ll = np.array(d["logpdf"], float)
        ok3 = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
        ok4 = ok3 & np.isfinite(md)
        inside = (y >= lo) & (y <= hi)
        stats[i] = (np.sum(inside & ok3), np.sum(ok3), np.sum(inside & ok4), np.sum(ok4),
                    np.sum((y <= md) & ok4), len(np.unique(y[np.isfinite(y)])))
        means[i] = (_series_mean(d["logpdf"], -20.0), _series_mean(d["crps"]))
        n[i] = len(ll)
        lls.append(ll)
    _save(out, sig=np.array(sig), name=np.array(name),
          study=np.array([k[0] for k in keys], dtype=str),
          series=np.array([k[1] for k in keys], dtype=str),
          method=np.array([k[2] for k in keys], dtype=str),
          n=n, stats=stats, means=means,
          first=np.array([first[k] for k in keys], dtype=np.int64),
          ll=np.concatenate(lls) if lls else np.zeros(0))
    return name


class _Unit:
    """A unit's cache. stats columns: central-90 hits and steps as the per-series
    file counts them, the same two and the count at or below the median as the
    coverage table counts them, and the number of distinct outcomes. means
    columns: floored mean log score, mean CRPS."""

    def __init__(self, name, light=False):
        with np.load(_cache_file("cells", name)) as z:
            self.sig = str(z["sig"])
            self.study, self.series, self.method = z["study"], z["series"], z["method"]
            self.n, self.stats, self.means, self.first = z["n"], z["stats"], z["means"], z["first"]
            self.ll = None if light else z["ll"]
        self.name = name
        self.off = np.concatenate([[0], np.cumsum(self.n)])
        self.files = [r[0] for r in json.loads(self.sig)[1]]

    def cell(self, i):
        return self.ll[self.off[i]:self.off[i + 1]]

    def where(self, study, method):
        return np.flatnonzero((self.study == study) & (self.method == method))


@functools.lru_cache(maxsize=48)
def _unit(name):
    return _Unit(name)


def _build_verdicts(job):
    """Per cell of one unit, the Diebold-Mariano verdict against the baseline cell
    of the same series (2 where there is none, or the step counts differ)."""
    name, base_units, sig = job
    u = _unit(name)
    base = {}
    for b in base_units:
        bu = _unit(b)
        st, se = bu.study.tolist(), bu.series.tolist()
        for i in np.flatnonzero(bu.method == BASELINE).tolist():
            base[(st[i], se[i])] = (bu, i)
    v = np.full(len(u.n), 2, np.int8)
    st, se, me = u.study.tolist(), u.series.tolist(), u.method.tolist()
    for i in range(len(v)):
        hit = None if me[i] == BASELINE else base.get((st[i], se[i]))
        if hit is None or hit[0].n[hit[1]] != u.n[i]:
            continue
        verdict, *_ = P.dm_contest(u.cell(i), hit[0].cell(hit[1]))
        v[i] = _V.get(verdict, 0)
    _save(_cache_file("verdicts", f"{name}|{BASELINE}"), sig=np.array(sig), verdict=v)
    return name


def _build_pair(job):
    """Verdicts of model a against model b on one study, over the series both
    scored with equal step counts. Dead series are removed when it is written."""
    study, a, b, ua_name, ub_name, sig = job
    ua, ub = _unit(ua_name), _unit(ub_name)
    wa, wb = ua.where(study, a), ub.where(study, b)
    ia = dict(zip(ua.series[wa].tolist(), wa.tolist()))
    ib = dict(zip(ub.series[wb].tolist(), wb.tolist()))
    ser = sorted(s for s in ia.keys() & ib.keys() if ua.n[ia[s]] == ub.n[ib[s]])
    v = np.zeros(len(ser), np.int8)
    for j, s in enumerate(ser):
        verdict, *_ = P.dm_contest(ua.cell(ia[s]), ub.cell(ib[s]))
        v[j] = _V.get(verdict, 0)
    _save(_cache_file("pairs", f"{study}|{a}|{b}"), sig=np.array(sig),
          series=np.array(ser, dtype=str), verdict=v,
          ia=np.array([ia[s] for s in ser], dtype=np.int64),
          ib=np.array([ib[s] for s in ser], dtype=np.int64))
    return study, a, b


def _run(fn, jobs, what):
    """Run the stale jobs, in CANON_JOBS processes when there are enough of them."""
    if not jobs:
        return
    print(f"[summarize] {what}: {len(jobs)} to build", flush=True)
    if JOBS <= 1 or len(jobs) < 4:
        for j in jobs:
            fn(j)
        return
    import multiprocessing
    with multiprocessing.Pool(JOBS) as pool:
        for _ in pool.imap_unordered(fn, jobs, chunksize=1):
            pass


def _ratio(cm, cb):
    return cm / cb if (cb and np.isfinite(cb) and cb > 0 and np.isfinite(cm)) else None


def main_weighted():
    """CANON_WEIGHTS: one table over a lead study, each step scored by the weighted
    sum over leads (see WEIGHTS)."""
    K = len(WEIGHTS)
    w = np.asarray(WEIGHTS, float)
    if np.any(w < 0) or w.sum() <= 0:
        raise SystemExit("CANON_WEIGHTS must be nonnegative with a positive sum")
    w = w / w.sum()
    stores = []
    for j in range(1, K + 1):
        paths = sorted(glob.glob(os.path.join(PREDS, f"h{j}", "*__*.csv")))
        if not paths:
            raise SystemExit(f"no lead-{j} files under {PREDS}/h{j}")
        s = load_files(paths)
        stores.append({(st, se, re.sub(r"\(k\d+\)$", "", m)): d for (st, se, m), d in s.items()})
    # a cell is scored only if every lead has it with the same step count
    keys = [k for k in stores[0] if all(k in s and len(s[k]["logpdf"]) == len(stores[0][k]["logpdf"])
                                        for s in stores[1:])]
    dead = set()
    if MIN_DISTINCT > 0:
        nd = {}
        for (st, se, _m) in keys:
            y = stores[0][(st, se, _m)]["y"]
            nd[(st, se)] = max(nd.get((st, se), 0), len(np.unique(y[np.isfinite(y)])))
        dead = {k for k, v in nd.items() if v < MIN_DISTINCT}
        print(f"[summarize] CANON_MIN_DISTINCT={MIN_DISTINCT}: dropped series with fewer distinct outcomes: "
              f"{dict(sorted(collections.Counter(st for st, _ in dead).items()))}", flush=True)
    cells = {}
    for k in keys:
        if (k[0], k[1]) in dead:
            continue
        ds = [s[k] for s in stores]
        ll = sum(wj * np.maximum(np.asarray(d["logpdf"], float), -20.0) for wj, d in zip(w, ds))
        cr = sum(wj * np.asarray(d["crps"], float) for wj, d in zip(w, ds))
        hit = cnt = med = 0.0
        for wj, d in zip(w, ds):
            y, lo, md, hi = (np.asarray(d[c], float) for c in ("y", "q05", "q50", "q95"))
            ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(md)
            hit += wj * np.sum((y >= lo) & (y <= hi) & ok)
            med += wj * np.sum((y <= md) & ok)
            cnt += wj * np.sum(ok)
        cells[k] = (ll, cr, hit, med, cnt)
    studies = sorted({k[0] for k in cells})
    methods = sorted({k[2] for k in cells})
    with open(os.path.join(OUT, f"canonical_summary_vs_laplace{SUFFIX}.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["study", "model", "n_series", "win", "draw", "loss",
                     "med_dLL", "q25_dLL", "q75_dLL", "med_crps_ratio"])
        for study in studies:
            for m in methods:
                if m == BASELINE:
                    continue
                ser = sorted(se for (st, se, mm) in cells if st == study and mm == m
                             and (st, se, BASELINE) in cells)
                if not ser:
                    continue
                rec = {"A": 0, "draw": 0, "B": 0}
                dlls, ratios = [], []
                for se in ser:
                    a, b = cells[(study, se, m)], cells[(study, se, BASELINE)]
                    v, *_ = P.dm_contest(a[0], b[0])
                    rec[v] += 1
                    dlls.append(_series_mean(a[0]) - _series_mean(b[0]))
                    r = _ratio(_series_mean(a[1]), _series_mean(b[1]))
                    if r is not None:
                        ratios.append(r)
                dlls = np.asarray(dlls, float)
                wr.writerow([study, m, len(ser), rec["A"], rec["draw"], rec["B"],
                             f"{np.nanmedian(dlls):.4f}", f"{np.nanpercentile(dlls, 25):.4f}",
                             f"{np.nanpercentile(dlls, 75):.4f}",
                             f"{np.nanmedian(ratios):.4f}" if ratios else ""])
    with open(os.path.join(OUT, f"canonical_summary_coverage{SUFFIX}.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["study", "method", "n_steps", "cov_central90", "cal_median"])
        for study in studies:
            for m in methods:
                tot = [c for (st, _se, mm), c in cells.items() if st == study and mm == m]
                n = sum(c[4] for c in tot)
                if n:
                    wr.writerow([study, m, int(round(n)), f"{sum(c[2] for c in tot) / n:.4f}",
                                 f"{sum(c[3] for c in tot) / n:.4f}"])

    def pair(a, b):
        v, *_ = P.dm_contest(a[0], b[0])
        return ({"A": "W", "B": "L"}.get(v, "D"), _series_mean(a[0]) - _series_mean(b[0]),
                _ratio(_series_mean(a[1]), _series_mean(b[1])))

    if PER_SERIES:
        # the same schema as the k=1 file; in90 and n_steps are the lead-weighted counts
        # times 1000, rounded, so their ratio is the weighted coverage
        with open(os.path.join(OUT, f"canonical_per_series{SUFFIX}.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["study", "series", "model", "verdict", "dLL", "crps_ratio", "in90", "n_steps"])
            for (st, se, m), c in sorted(cells.items()):
                if m == BASELINE:
                    wr.writerow([st, se, m, "base", "0", "1", int(round(1000 * c[2])), int(round(1000 * c[4]))])
                elif (st, se, BASELINE) in cells and (not PER_SERIES_MODELS or m in PER_SERIES_MODELS):
                    v, dll, r = pair(c, cells[(st, se, BASELINE)])
                    wr.writerow([st, se, m, v, f"{dll:.4f}", "" if r is None else f"{r:.4f}",
                                 int(round(1000 * c[2])), int(round(1000 * c[4]))])
    if PAIRS:
        with open(os.path.join(OUT, f"canonical_pairs{SUFFIX}.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["study", "series", "a", "b", "verdict", "dLL", "crps_ratio"])
            for study in studies:
                for i, a in enumerate(PAIRS):
                    for b in PAIRS[i + 1:]:
                        if not _pair_wanted(a, b):
                            continue
                        for se in sorted(se for (st, se, mm) in cells if st == study and mm == a
                                         and (st, se, b) in cells):
                            v, dll, r = pair(cells[(study, se, a)], cells[(study, se, b)])
                            wr.writerow([study, se, a, b, v, f"{dll:.4f}", "" if r is None else f"{r:.4f}"])
    print(f"[summarize] leads 1..{K} weighted; {len(cells)} (study,series,method) cells; "
          f"studies={studies}; methods={methods}", flush=True)


def main():
    if WEIGHTS:
        return main_weighted()
    if os.environ.get("CANON_LOADER", "") in ("full", "csv"):
        return main_full()
    paths = sorted(glob.glob(os.path.join(PREDS, "*__*.csv")))
    if not paths:
        print("[summarize] no per-step data yet under preds/", flush=True)
        return
    rank = {os.path.basename(p): i for i, p in enumerate(paths)}
    units = {}
    for p in paths:
        units.setdefault(_unit_name(p), []).append(p)

    def stale(us):
        return [(nm, ps) for nm, ps in us.items() if _cached_sig(_cache_file("cells", nm)) != _sig(ps)]

    _run(_build_cells, stale(units), "units")

    # A (study, method) must live in one unit, or duplicate steps could not be
    # resolved in file order. Units that share one are parsed again as one.
    owner, parent = {}, {nm: nm for nm in units}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for nm in units:
        u = _Unit(nm, light=True)
        for k in set(zip(u.study.tolist(), u.method.tolist())):
            o = owner.setdefault(k, nm)
            if o != nm and find(o) != find(nm):
                parent[find(nm)] = find(o)
    comps = collections.defaultdict(list)
    for nm in units:
        comps[find(nm)].append(nm)
    merged = {}
    for members in comps.values():
        if len(members) > 1:
            merged["merged:" + "+".join(sorted(members))] = sorted(p for m_ in members for p in units.pop(m_))
    if merged:
        print(f"[summarize] {len(merged)} merged units (arms sharing a method): {sorted(merged)}", flush=True)
        _run(_build_cells, stale(merged), "merged units")
        units.update(merged)

    # one light pass: where each (study, method) lives, the baseline cells, and
    # the number of distinct outcomes of each series
    groups, sigs, ndist, binfo = {}, {}, {}, collections.defaultdict(dict)
    for nm in units:
        u = _Unit(nm, light=True)
        sigs[nm] = u.sig
        st, se, me = u.study.tolist(), u.series.tolist(), u.method.tolist()
        nd = u.stats[:, 5].tolist()
        for i in range(len(st)):
            groups[(st[i], me[i])] = nm
            k = (st[i], se[i])
            if nd[i] > ndist.get(k, -1):
                ndist[k] = nd[i]
            if me[i] == BASELINE:
                binfo[st[i]][se[i]] = (int(u.n[i]), float(u.means[i, 0]), float(u.means[i, 1]))
    dead = {k for k, v in ndist.items() if v < MIN_DISTINCT} if MIN_DISTINCT > 0 else set()
    if MIN_DISTINCT > 0:
        dropped = collections.Counter(study for study, _ in dead)
        print(f"[summarize] CANON_MIN_DISTINCT={MIN_DISTINCT}: dropped series with fewer distinct outcomes: "
              f"{dict(sorted(dropped.items()))}", flush=True)
    by_study, in_unit = collections.defaultdict(list), collections.defaultdict(set)
    for (st, m), nm in groups.items():
        by_study[st].append(m)
        if m != BASELINE:
            in_unit[nm].add(st)

    vjobs = []
    for nm in units:
        bu = sorted({groups[(st, BASELINE)] for st in in_unit[nm] if (st, BASELINE) in groups})
        if bu:
            sig = json.dumps([_CACHE_VERSION, BASELINE, sigs[nm], [sigs[b] for b in bu]])
            if _cached_sig(_cache_file("verdicts", f"{nm}|{BASELINE}")) != sig:
                vjobs.append((nm, bu, sig))
    _run(_build_verdicts, vjobs, f"verdicts vs {BASELINE}")

    @functools.lru_cache(maxsize=48)
    def verdicts(nm):
        with np.load(_cache_file("verdicts", f"{nm}|{BASELINE}")) as z:
            return z["verdict"]

    def live_cells(study, m):
        u = _unit(groups[(study, m)])
        idx = u.where(study, m)
        return u, [(s, i) for s, i in zip(u.series[idx].tolist(), idx.tolist()) if (study, s) not in dead]

    # ---- paired comparison of each model vs the baseline, and coverage ----
    ps_fh = open(os.path.join(OUT, f"canonical_per_series{SUFFIX}.csv"), "w", newline="") if PER_SERIES else None
    ps = csv.writer(ps_fh) if ps_fh else None
    if ps:
        ps.writerow(["study", "series", "model", "verdict", "dLL", "crps_ratio", "in90", "n_steps"])
    cov_rows, base_rows, n_cells = [], [], 0
    live_studies, live_methods = set(), set()
    with open(os.path.join(OUT, f"canonical_summary_vs_laplace{SUFFIX}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["study", "model", "n_series", "win", "draw", "loss",
                    "med_dLL", "q25_dLL", "q75_dLL", "med_crps_ratio"])
        for study in sorted(by_study):
            b = binfo.get(study, {})
            for m in sorted(by_study[study]):
                u, live = live_cells(study, m)
                if not live:
                    continue
                n_cells += len(live)
                live_studies.add(study)
                live_methods.add(m)
                tot = u.stats[[i for _, i in live]].sum(axis=0).tolist()
                if tot[3]:
                    cov_rows.append([study, m, tot[3], f"{tot[2] / tot[3]:.4f}", f"{tot[4] / tot[3]:.4f}"])
                if m == BASELINE:
                    for s, i in live:
                        base_rows.append((rank[u.files[u.first[i]]], i, study, s,
                                          int(u.stats[i, 0]), int(u.stats[i, 1])))
                    continue
                common = sorted((s, i) for s, i in live if s in b and b[s][0] == u.n[i])
                if not common:
                    continue
                ver = verdicts(u.name)
                rec = {1: 0, 0: 0, -1: 0}
                dlls, ratios = [], []
                for s, i in common:
                    v = int(ver[i])
                    rec[v] += 1
                    dll = float(u.means[i, 0]) - b[s][1]
                    dlls.append(dll)
                    ratio = _ratio(float(u.means[i, 1]), b[s][2])
                    if ratio is not None:
                        ratios.append(ratio)
                    if ps and (not PER_SERIES_MODELS or m in PER_SERIES_MODELS):
                        ps.writerow([study, s, m, _VERDICT[v], f"{dll:.4f}",
                                     "" if ratio is None else f"{ratio:.4f}",
                                     int(u.stats[i, 0]), int(u.stats[i, 1])])
                dlls = np.asarray(dlls, float)
                w.writerow([study, m, len(common), rec[1], rec[0], rec[-1],
                            f"{np.nanmedian(dlls):.4f}",
                            f"{np.nanpercentile(dlls, 25):.4f}",
                            f"{np.nanpercentile(dlls, 75):.4f}",
                            f"{np.nanmedian(ratios):.4f}" if ratios else ""])
    if ps:
        # the baseline's own coverage per series, in store order
        for _, _, st, s, h, n in sorted(base_rows):
            ps.writerow([st, s, BASELINE, "base", "0", "1", h, n])
        ps_fh.close()
    with open(os.path.join(OUT, f"canonical_summary_coverage{SUFFIX}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["study", "method", "n_steps", "cov_central90", "cal_median"])
        w.writerows(cov_rows)

    if PAIRS:
        todo = [(study, a, bm) for study in sorted(live_studies)
                for i, a in enumerate(PAIRS) for bm in PAIRS[i + 1:]
                if (study, a) in groups and (study, bm) in groups and _pair_wanted(a, bm)]
        psig = {t: json.dumps([_CACHE_VERSION, sigs[groups[(t[0], t[1])]], sigs[groups[(t[0], t[2])]]]) for t in todo}
        _run(_build_pair, [(st, a, bm, groups[(st, a)], groups[(st, bm)], psig[(st, a, bm)])
                           for (st, a, bm) in todo
                           if _cached_sig(_cache_file("pairs", f"{st}|{a}|{bm}")) != psig[(st, a, bm)]], "pairs")
        with open(os.path.join(OUT, f"canonical_pairs{SUFFIX}.csv"), "w", newline="") as pf:
            pw = csv.writer(pf)
            pw.writerow(["study", "series", "a", "b", "verdict", "dLL", "crps_ratio"])
            for (study, a, bm) in todo:
                ua, ub = _unit(groups[(study, a)]), _unit(groups[(study, bm)])
                with np.load(_cache_file("pairs", f"{study}|{a}|{bm}")) as z:
                    ser, ver, ia, ib = z["series"].tolist(), z["verdict"].tolist(), z["ia"].tolist(), z["ib"].tolist()
                for s, v, i, j in zip(ser, ver, ia, ib):
                    if (study, s) in dead:
                        continue
                    dll = float(ua.means[i, 0]) - float(ub.means[j, 0])
                    r = _ratio(float(ua.means[i, 1]), float(ub.means[j, 1]))
                    pw.writerow([study, s, a, bm, _VERDICT[v], f"{dll:.4f}", "" if r is None else f"{r:.4f}"])
        print(f"[summarize] pairs over {len(PAIRS)} models written", flush=True)

    # ---- real minus null, paired per series (see main_full) ----
    cross = os.environ.get("CANON_CROSS", "")
    if cross:
        null_st, real_st = cross.split("=")
        ll = {}
        for st in (null_st, real_st):
            for m in by_study.get(st, []):
                u, live = live_cells(st, m)
                for s, i in live:
                    ll[(st, s, m)] = float(u.means[i, 0])
        with open(os.path.join(OUT, f"canonical_summary_cross{SUFFIX}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["null_study", "real_study", "model", "n_series",
                        "med_ddLL", "q25_ddLL", "q75_ddLL"])
            for m in sorted(live_methods):
                if m == BASELINE:
                    continue
                dd = []
                for (st, s, mm) in ll:
                    if st != null_st or mm != m or (st, s, BASELINE) not in ll:
                        continue
                    sid = s.split(":", 1)[1]
                    if (real_st, sid, m) not in ll or (real_st, sid, BASELINE) not in ll:
                        continue
                    dd.append((ll[(real_st, sid, m)] - ll[(real_st, sid, BASELINE)])
                              - (ll[(st, s, m)] - ll[(st, s, BASELINE)]))
                if dd:
                    dd = np.asarray(dd, float)
                    w.writerow([null_st, real_st, m, len(dd), f"{np.nanmedian(dd):.4f}",
                                f"{np.nanpercentile(dd, 25):.4f}", f"{np.nanpercentile(dd, 75):.4f}"])

    print(f"[summarize] {n_cells} (study,series,method) cells; "
          f"studies={sorted(live_studies)}; methods={sorted(live_methods)}", flush=True)


if __name__ == "__main__":
    main()
