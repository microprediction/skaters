"""Pre-materialize each corpus arm to a compact offline cache, once.

corpus.iter_arm enumerates the FRED universe (network) and runs per-series
frequency checks every call. The week-long driver would pay that on every
(model x corpus) subprocess, every round, and would depend on FRED being
reachable for a week. This writes the fully qualified (sid, title, changes) list
per arm to benchmarks/preds/_corpus_<arm>.jsonl so run_arm.py reads it offline
and instantly. Run once (network available):

    PYTHONPATH=src:benchmarks .venv-sota/bin/python benchmarks/build_corpus_cache.py

Re-run to refresh after enlarging the cache. Gitignored (regenerable, large).
"""
from __future__ import annotations
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus

PREDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preds")
ARMS = os.environ.get("CORPUS_ARMS", "daily weekly monthly m4-hourly").split()
LIMIT = int(os.environ.get("CORPUS_LIMIT", "4000"))


def main():
    os.makedirs(PREDS, exist_ok=True)
    for arm in ARMS:
        path = os.path.join(PREDS, f"_corpus_{arm}.jsonl")
        t0 = time.time()
        n = 0
        with open(path, "w") as fh:
            seen = set()
            for sid, title, ch in corpus.iter_arm(arm, limit=LIMIT):
                if sid in seen:      # the enumeration yielded 356 daily series twice
                    continue
                seen.add(sid)
                fh.write(json.dumps({"sid": sid, "title": title,
                                     "ch": [float(x) for x in ch]}) + "\n")
                n += 1
                if n % 200 == 0:
                    print(f"  [{arm}] {n} ...", flush=True)
        print(f"[{arm}] cached {n} series in {time.time()-t0:.0f}s -> {path}", flush=True)


def _m4_levels():
    import csv
    out = {}
    if os.path.exists(corpus._M4_CACHE):
        with open(corpus._M4_CACHE, newline="") as f:
            for row in csv.reader(f):
                if row and row[0] != "V1":
                    out[row[0].strip('"')] = [float(v) for v in row[1:] if v not in ("", "NA")]
    return out


def level_anchors():
    """CORPUS_LEVELS=1: write preds/_levels_<arm>.jsonl beside the existing cache.

    The cache holds only the changes, so a level rebuilt from them is missing
    its starting value (and, for log-differenced series, the fact that it is a
    log). This records, per cached series, the LEVEL its change series ends on
    and whether the changes are log-differences: {"sid", "last", "log"}. With
    that the level path is exact: last - (later changes), in logs if "log".

    Offline and read-only on the cache: levels come from the local FRED files
    (or the M4 file), the changes are recomputed and must reproduce the cached
    ones (the local file may have grown since, so the cached series is matched
    as a prefix). A series that cannot be matched gets no anchor and the
    levels-fed arms do not score it.
    """
    import math
    import struct
    import fred
    m4 = None
    for arm in ARMS:
        src = os.path.join(PREDS, f"_corpus_{arm}.jsonl")
        if not os.path.exists(src):
            print(f"[{arm}] no cache, skipped", flush=True)
            continue
        dst = os.path.join(PREDS, f"_levels_{arm}.jsonl")
        n = ok = npts = n32 = 0
        worst = 0.0
        with open(src) as fh, open(dst + ".tmp", "w") as out:
            for line in fh:
                r = json.loads(line)
                sid, ch = r["sid"], r["ch"]
                n += 1
                if arm == "m4-hourly":
                    m4 = m4 if m4 is not None else _m4_levels()
                    vals = m4.get(sid)
                else:
                    vals = [v for _, v in fred._load_levels_local(sid)] if hasattr(fred, "_load_levels_local") \
                        else ([v for _, v in fred._load_levels(sid)]
                              if os.path.exists(os.path.join(fred._CACHE, f"{sid}.csv")) else None)
                if not vals or len(vals) < len(ch) + 1:
                    continue
                vals = vals[:len(ch) + 1]                 # the cached series as a prefix of today's file
                is_log = all(v > 0 for v in vals)
                re = [(math.log(b) - math.log(a)) if is_log else (b - a) for a, b in zip(vals[:-1], vals[1:])]
                if any(abs(a - b) > 1e-9 * max(1.0, abs(b)) for a, b in zip(re, ch)):
                    continue
                out.write(json.dumps({"sid": sid, "last": vals[-1], "log": is_log}) + "\n")
                ok += 1
                # Verify the path the levels-fed arms will actually use: rebuilt backward
                # from the anchor with the CACHED changes (arm_adapters._level_ctx_batch),
                # against the levels in the file. Reported in float64 relative error and
                # as the count of values that differ once cast to float32, which is what
                # the models see.
                acc = 0.0
                for i in range(len(ch), -1, -1):          # vals[i] is the level before change i
                    rebuilt = math.exp(math.log(vals[-1]) - acc) if is_log else vals[-1] - acc
                    rel = abs(rebuilt - vals[i]) / max(abs(vals[i]), 1e-300)
                    worst = max(worst, rel)
                    npts += 1
                    if struct.pack("f", rebuilt) != struct.pack("f", vals[i]):
                        n32 += 1
                    if i > 0:
                        acc += ch[i - 1]
        os.replace(dst + ".tmp", dst)
        print(f"[{arm}] level anchors for {ok} of {n} cached series -> {dst}", flush=True)
        print(f"[{arm}] rebuilt vs actual levels: max relative error {worst:.2e} over {npts} values; "
              f"{n32} differ after the float32 cast", flush=True)


if __name__ == "__main__":
    if os.environ.get("CORPUS_LEVELS", "") == "1":
        level_anchors()
    else:
        main()
