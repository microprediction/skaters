"""Canonical arm runner: score one or more methods on a corpus arm and append
per-step rows in the one predictions.py schema.

Every arm (laplace, the foundation models, ...) records the SAME thing per
(series, method, step): the realized change and the predictive it was scored
against. All derived metrics (LL, CRPS, coverage, Diebold-Mariano win/draw/loss,
sandwich lift) come from that one store. Runs in whichever venv has the model;
skaters is pure-Python on PYTHONPATH so it imports everywhere.

    PYTHONPATH=src:benchmarks \
      ARM_METHODS=Sundial ARM_CORPUS=monthly PRED_OUT=preds_sundial.csv \
      FM_DEVICE=cpu .venv-sundial/bin/python benchmarks/run_arm.py

Env:
  ARM_METHODS   comma list of methods in arm_adapters.REGISTRY (e.g. "laplace",
                "Sundial,laplace"). Required.
  ARM_CORPUS    corpus arm: daily | weekly | monthly | m4-hourly. Required.
  PRED_OUT      output CSV (canonical schema). Required.
  ARM_MAX       cap series per arm (0 = all). Smoke tests.
  ARM_REGIME    econ | price: keep only that stratum (default both).
  ARM_SPLIT     train | valid: keep one half of the family split (learned_split.py).
  ARM_NSHARD / ARM_SHARDS   fleet sharding by series residue (disjoint files).
  FM_CTX / FM_TEST / FM_DEVICE / FM_SAMPLES   inference protocol (foundation_study).

Resumable: skips any (series, method) already present in PRED_OUT.
"""
from __future__ import annotations
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fred
fred.load_env_keys(("YHAT_MODELS_TOKEN", "TABPFN_TOKEN"))   # gated arms: tokens from the gitignored .env

import corpus
import arm_adapters as aa
from predictions import PredictionWriter

_PREDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preds")
_PRICE = {"equity", "fx", "commodity"}


def regime(title):
    """price vs econ, from the series title — the study's regime stratum axis."""
    try:
        import fred_universe as fu
        return "price" if fu.asset_class(title or "") in _PRICE else "econ"
    except Exception:                       # noqa: BLE001
        return "econ"


def iter_series(arm):
    """Yield (sid, title, changes) for the arm: from the offline corpus cache
    (build_corpus_cache.py) if present — no network, no re-enumeration — else
    fall back to the live corpus.iter_arm."""
    cache = os.path.join(_PREDS, f"_corpus_{arm}.jsonl")
    if os.path.exists(cache):
        with open(cache) as fh:
            for line in fh:
                r = json.loads(line)
                yield r["sid"], r["title"], r["ch"]
    else:
        yield from corpus.iter_arm(arm)

CTX, TEST = aa.CTX, aa.TEST
METHODS = [m for m in os.environ.get("ARM_METHODS", "").split(",") if m]
ARM = os.environ.get("ARM_CORPUS", "")
OUT = os.environ.get("PRED_OUT", "")
ARM_MAX = int(os.environ.get("ARM_MAX", 0))
REGIME = os.environ.get("ARM_REGIME", "")     # econ | price | "" (both)
SPLIT = os.environ.get("ARM_SPLIT", "")       # train | valid | "" (both): the family split (learned_split)
PREMAX = int(os.environ.get("ARM_PREMAX", 0))  # cap series before the split (0 = none)
ARM_H = int(os.environ.get("ARM_H", "1"))     # forecast horizon k (1 = canonical study)
# ARM_LEADS=K scores leads 1..K in one pass: PRED_OUT must contain "{h}" and lead j is
# written to PRED_OUT.format(h=j). Methods may be per-lead arms (each lead from
# make_registry(j), the model asked for j steps) or multi-lead arms "name(kK)" (one
# K-step request per origin, every lead read from it); see aa.make_multilead_registry.
LEADS = int(os.environ.get("ARM_LEADS", "0"))
NSHARD = int(os.environ.get("ARM_NSHARD", 1))
SHARDS = {int(s) for s in os.environ.get("ARM_SHARDS", "0").split(",") if s != ""}
# context + test window + lag headroom + horizon shift (h-1 for the k-step origin)
MINLEN = CTX + TEST + 12 + max(0, max(ARM_H, LEADS) - 1)
REGISTRY = aa.make_registry(ARM_H)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {(r["series"], r["method"]) for r in csv.DictReader(fh)}


def select_series():
    """The corpus series this run scores, after the regime, cap, split and shard filters."""
    series = list(iter_series(ARM))
    if REGIME:
        series = [x for x in series if regime(x[1]) == REGIME]
    if PREMAX:
        series = series[:PREMAX]
    if SPLIT:
        from learned_split import split_of
        series = [x for x in series if split_of(x[0]) == SPLIT]
    if ARM_MAX:
        series = series[:ARM_MAX]
    return [(j, x) for j, x in enumerate(series) if j % NSHARD in SHARDS]


def main_leads():
    """ARM_LEADS=K: leads 1..K for every method in one pass over the series."""
    if "{h}" not in OUT:
        sys.exit("ARM_LEADS needs PRED_OUT containing {h}")
    multi = aa.make_multilead_registry(LEADS)
    per = {h: aa.make_registry(h) for h in range(1, LEADS + 1)}
    for m in METHODS:
        if m not in multi and m not in per[1]:
            sys.exit(f"unknown method {m!r}; multi-lead arms: {sorted(multi)}")
    outs = {h: OUT.format(h=h) for h in range(1, LEADS + 1)}
    for p in outs.values():
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    done = {h: done_keys(p) for h, p in outs.items()}
    writers = {h: PredictionWriter(p) for h, p in outs.items()}
    series = select_series()
    print(f"[run_arm] {ARM}: {len(series)} series, leads 1..{LEADS}, methods={METHODS} "
          f"CTX={CTX} TEST={TEST} dev={aa.DEVICE}", flush=True)
    scored = skipped = 0
    for j, (sid, title, ch) in series:
        ch = ch[-aa.fs.HIST:]
        if len(ch) < MINLEN:
            skipped += 1
            continue
        y = ch[len(ch) - TEST:]
        study = f"{ARM}:{regime(title)}"
        for m in METHODS:
            if all((sid, m) in done[h] for h in outs):
                continue
            t = time.time()
            try:                                   # one bad series must not end the job
                if m in multi:
                    by_lead = multi[m](ch)
                else:
                    by_lead = {h: per[h][m](ch) for h in outs}
            except Exception as e:                 # noqa: BLE001
                print(f"  {ARM} {j} {sid} {m} failed: {e}", flush=True)
                continue
            if by_lead is None or any(by_lead.get(h) is None for h in outs):
                print(f"  {ARM} {j} {sid} {m} failed", flush=True)
                continue
            for h, dists in by_lead.items():
                if (sid, m) in done[h]:
                    continue
                for step, d in enumerate(dists):
                    writers[h].step(study, sid, m, step, float(y[step]), dist=d)
                writers[h].flush()
            print(f"  {ARM} {j} {sid} {m} ({time.time()-t:.1f}s)", flush=True)
        scored += 1
    for w in writers.values():
        w.close()
    print(f"[run_arm] done: scored {scored}, skipped {skipped} (too short)", flush=True)


def main():
    if LEADS:
        return main_leads()
    if not (METHODS and ARM and OUT):
        sys.exit("set ARM_METHODS, ARM_CORPUS, PRED_OUT")
    for m in METHODS:
        if m not in REGISTRY:
            sys.exit(f"unknown method {m!r}; have {sorted(REGISTRY)}")
    done = done_keys(OUT)
    writer = PredictionWriter(OUT)
    series = list(iter_series(ARM))
    if REGIME:
        series = [x for x in series if regime(x[1]) == REGIME]
    if PREMAX:                                  # cap BEFORE the split: pairs with a capped laplace run
        series = series[:PREMAX]
    if SPLIT:
        from learned_split import split_of
        series = [x for x in series if split_of(x[0]) == SPLIT]
    if ARM_MAX:
        series = series[:ARM_MAX]
    series = [(j, x) for j, x in enumerate(series) if j % NSHARD in SHARDS]
    print(f"[run_arm] {ARM}: {len(series)} series (shard {sorted(SHARDS)}/{NSHARD}), "
          f"methods={METHODS} CTX={CTX} TEST={TEST} h={ARM_H} dev={aa.DEVICE}", flush=True)

    # level anchors (build_corpus_cache.py, CORPUS_LEVELS=1): the level each cached
    # change series ends on, read only when a levels-fed arm is requested
    anchors = {}
    apath = os.path.join(_PREDS, f"_levels_{ARM}.jsonl")
    if any("(levels" in m for m in METHODS) and os.path.exists(apath):
        with open(apath) as fh:
            for line in fh:
                r = json.loads(line)
                anchors[r["sid"]] = (float(r["last"]), bool(r["log"]))

    _m4 = {}

    def actual_levels(sid, n_changes):
        """The ACTUAL levels behind a cached change series, from the source file
        (never rebuilt from the changes: a rebuilt path differs from the file in
        the last float32 digit on ~0.1-0.9% of FRED values, enough to turn a flat
        series into a jittering one). The anchor file certifies that the first
        n_changes + 1 file values reproduce the cached changes."""
        if ARM == "m4-hourly":
            if not _m4:
                import build_corpus_cache
                _m4.update(build_corpus_cache._m4_levels())
            vals = _m4.get(sid)
        else:
            import fred
            vals = [v for _, v in fred._load_levels(sid)] \
                if os.path.exists(os.path.join(fred._CACHE, f"{sid}.csv")) else None
        if not vals or len(vals) < n_changes + 1:
            return None
        return vals[:n_changes + 1]

    scored = skipped = 0
    for j, (sid, title, ch) in series:
        aa.LEVEL_ANCHOR = anchors.get(sid)
        aa.LEVEL_PATH = actual_levels(sid, len(ch)) if aa.LEVEL_ANCHOR is not None else None
        ch = ch[-aa.fs.HIST:]
        if len(ch) < MINLEN:
            skipped += 1
            continue
        start = len(ch) - TEST
        y = ch[start:]
        todo = [m for m in METHODS if (sid, m) not in done]
        if not todo:
            continue
        study = f"{ARM}:{regime(title)}"     # stratum = frequency x regime (radar axes)
        for m in todo:
            t = time.time()
            dists = REGISTRY[m](ch)
            if dists is None:
                continue
            for step, d in enumerate(dists):
                writer.step(study, sid, m, step, float(y[step]), dist=d)
            writer.flush()
            print(f"  {ARM} {j} {sid} {m} ({time.time()-t:.1f}s)", flush=True)
        scored += 1
    writer.close()
    print(f"[run_arm] done: scored {scored}, skipped {skipped} (too short)", flush=True)


if __name__ == "__main__":
    main()
