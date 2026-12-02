"""summarize_canonical: the incremental path writes the same bytes as the
whole-store path, rebuilds only what changed, and applies the distinct-outcomes
rule to every output."""
import csv
import math
import os
import random
import subprocess
import sys

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
HEAD = ["study", "series", "method", "step", "y", "mean", "std", "q05", "q50", "q95", "logpdf", "crps"]
TABLES = ["canonical_summary_vs_laplace.csv", "canonical_summary_coverage.csv",
          "canonical_per_series.csv", "canonical_pairs.csv"]


def _rows(rng, study, series, method, steps, dead=False, bias=0.0):
    out = []
    for t in steps:
        y = 0.0 if dead else round(rng.gauss(0, 1), 4)
        mu = round(bias + rng.gauss(0, 0.3), 4)
        sd = round(0.8 + rng.random(), 4)
        ll = round(-0.5 * math.log(2 * math.pi * sd * sd) - 0.5 * ((y - mu) / sd) ** 2, 6)
        out.append([study, series, method, t, y, mu, sd, round(mu - 1.645 * sd, 4), mu,
                    round(mu + 1.645 * sd, 4), ll, round(abs(y - mu) * 0.6 + 0.1 * sd, 6)])
    return out


def _write(path, rows, mode="w"):
    with open(path, mode, newline="") as fh:
        w = csv.writer(fh)
        if mode == "w":
            w.writerow(HEAD)
        w.writerows(rows)


def _store(preds):
    rng = random.Random(7)
    steps = list(range(16))
    ys = {}                                   # the outcomes are shared by every method

    def rows(study, s, m, st=steps, bias=0.0):
        r = _rows(rng, study, s, m, st, dead=(s == "dead"), bias=bias)
        for row in r:
            row[4] = ys.setdefault((study, s, row[3]), row[4])
        return r

    names = [f"s{i:02d}" for i in range(12)] + ["dead"]
    for shard in (0, 1):
        mine = names[shard::2]
        _write(os.path.join(preds, f"laplace__c.s{shard}.csv"),
               [r for s in mine for r in rows("c:econ", s, "laplace")])
    # one file, two methods, and a second study
    _write(os.path.join(preds, "armA__c.csv"),
           [r for s in names for m in ("A", "A(wide)") for r in rows("c:econ", s, m, bias=0.2)]
           + [r for s in names[:4] for r in rows("c:price", s, "A")])
    # shards, a repeated shard, and a series still being written (fewer steps)
    b0 = [r for s in names[:7] for r in rows("c:econ", s, "B", bias=-0.1)]
    b1 = [r for s in names[7:] for r in rows("c:econ", s, "B", st=steps[:9] if s == "s09" else steps)]
    _write(os.path.join(preds, "armB__c.s0.csv"), b0)
    _write(os.path.join(preds, "armB__c.s1.csv"), b1)
    _write(os.path.join(preds, "armB__c.s2.csv"), b0[:40])
    # baseline rows for one more study in another arm's file: two files share a method
    _write(os.path.join(preds, "zz__c.csv"),
           [r for s in names[:4] for r in rows("c:price", s, "laplace")]
           + [r for r in rows("c:econ", "s00", "laplace")])
    return rows


def _run(preds, out, cache, loader):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, CANON_PREDS=preds, CANON_OUT=out, CANON_CACHE=cache, CANON_LOADER=loader,
               CANON_PER_SERIES="1", CANON_PAIRS="laplace,A,B,A(wide)", CANON_SUFFIX="",
               CANON_BASELINE="laplace", CANON_MIN_DISTINCT="3", CANON_JOBS="1")
    r = subprocess.run([sys.executable, os.path.join(BENCH, "summarize_canonical.py")],
                       env=env, capture_output=True, text=True, cwd=BENCH)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _same(a, b):
    for t in TABLES:
        with open(os.path.join(a, t), "rb") as fa, open(os.path.join(b, t), "rb") as fb:
            assert fa.read() == fb.read(), t


def test_incremental_matches_whole_store(tmp_path):
    preds, cache = str(tmp_path / "preds"), str(tmp_path / "cache")
    os.makedirs(preds)
    rows = _store(preds)
    full, inc = str(tmp_path / "full"), str(tmp_path / "inc")

    _run(preds, full, cache, "full")
    first = _run(preds, inc, cache, "")
    _same(full, inc)
    assert "merged units" in first            # laplace rows live in two arms' files

    # the rule reaches every table
    for t in TABLES:
        with open(os.path.join(inc, t)) as fh:
            assert not any(r.get("series") == "dead" for r in csv.DictReader(fh)), t
    with open(os.path.join(inc, "canonical_pairs.csv")) as fh:
        assert sum(1 for _ in fh) > 20

    # nothing changed: nothing is built
    assert "to build" not in _run(preds, inc, cache, "")
    _same(full, inc)

    # one arm grows: only its unit is parsed again
    _write(os.path.join(preds, "armB__c.s1.csv"), rows("c:econ", "s09", "B", st=list(range(9, 16))), mode="a")
    again = _run(preds, inc, cache, "")
    assert "units: 1 to build" in again
    _run(preds, full, cache, "full")
    _same(full, inc)
