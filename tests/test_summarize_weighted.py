"""summarize_canonical CANON_WEIGHTS: the horizon-weighted tables over a lead study.

A two-lead store with values chosen by hand checks the weighted log-score gap,
CRPS ratio and coverage against figures worked out below, and a one-lead run
must reproduce the ordinary summary of the same files."""
import csv
import os
import subprocess
import sys

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
HEAD = ["study", "series", "method", "step", "y", "mean", "std", "q05", "q50", "q95", "logpdf", "crps"]
N = 10
Y = [0.3, -1.2, 0.7, 2.1, -0.4, 0.9, -2.5, 1.6, 0.05, -0.8]       # ten distinct outcomes


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEAD)
        w.writerows(rows)


def _cells(method, ll, crps, lo, hi):
    return [["c:econ", "s1", method, t, Y[t], 0.0, 1.0, lo, 0.0, hi, ll(t), crps(t)] for t in range(N)]


def _summary(env, out):
    e = dict(os.environ, CANON_OUT=str(out), CANON_JOBS="1", **env)
    subprocess.run([sys.executable, os.path.join(BENCH, "summarize_canonical.py")], check=True, env=e,
                   capture_output=True, text=True)
    vs = {r["model"]: r for r in csv.DictReader(open(out / "canonical_summary_vs_laplace.csv"))}
    cov = {r["method"]: r for r in csv.DictReader(open(out / "canonical_summary_coverage.csv"))}
    return vs, cov


def _store(root):
    # lead 1: laplace scores -1.0 every step, M scores -1.0 + 0.1 t; lead 2: laplace -2.0,
    # M -2.5. Intervals: laplace [-1, 1] at both leads; M [-3, 3] at lead 1, [-0.5, 0.5] at lead 2.
    for j, (lap, m, mlo, mhi) in enumerate([(-1.0, lambda t: -1.0 + 0.1 * t, -3.0, 3.0),
                                            (-2.0, lambda t: -2.5, -0.5, 0.5)], start=1):
        d = root / f"h{j}"
        d.mkdir()
        _write(d / "laplace__c.csv", _cells("laplace", lambda t, v=lap: v, lambda t: 1.0, -1.0, 1.0))
        _write(d / "M__c.csv", _cells("M(k2)", m, lambda t, j=j: 0.5 * j, mlo, mhi))


def test_two_leads_hand_computed(tmp_path):
    _store(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    vs, cov = _summary({"CANON_PREDS": str(tmp_path), "CANON_WEIGHTS": "3,1",
                        "CANON_CACHE": str(tmp_path / "cache")}, out)
    # weights 0.75, 0.25. M's weighted score: 0.75(-1 + 0.1 t) + 0.25(-2.5), mean over
    # t = 0..9 is 0.75(-1 + 0.45) - 0.625 = -1.0375; laplace's is 0.75(-1) + 0.25(-2) = -1.25
    assert abs(float(vs["M"]["med_dLL"]) - 0.2125) < 1e-4
    # CRPS: M 0.75(0.5) + 0.25(1.0) = 0.625 against laplace's 1.0
    assert abs(float(vs["M"]["med_crps_ratio"]) - 0.625) < 1e-4
    # the differential rises 0.1 a step from -0.25 to +0.65: positive on average, not constant
    assert int(vs["M"]["n_series"]) == 1
    # coverage: M covers all ten at lead 1 and the three |y| <= 0.5 at lead 2
    assert abs(float(cov["M"]["cov_central90"]) - (0.75 * 10 + 0.25 * 3) / 10) < 1e-4
    # laplace covers the six |y| <= 1 (0.3, 0.7, -0.4, 0.9, 0.05, -0.8) at both leads
    assert abs(float(cov["laplace"]["cov_central90"]) - 0.6) < 1e-4


def test_one_lead_matches_the_ordinary_summary(tmp_path):
    _store(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    vs_w, cov_w = _summary({"CANON_PREDS": str(tmp_path), "CANON_WEIGHTS": "1",
                            "CANON_CACHE": str(tmp_path / "c1")}, a)
    vs_o, cov_o = _summary({"CANON_PREDS": str(tmp_path / "h1"), "CANON_CACHE": str(tmp_path / "c2")}, b)
    assert vs_w["M"] == dict(vs_o["M(k2)"], model="M")
    assert cov_w["M"] == dict(cov_o["M(k2)"], method="M")
    assert cov_w["laplace"] == cov_o["laplace"]


def test_weighted_pairs_and_per_series(tmp_path):
    _store(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    _summary({"CANON_PREDS": str(tmp_path), "CANON_WEIGHTS": "3,1", "CANON_PER_SERIES": "1",
              "CANON_PAIRS": "M,laplace", "CANON_CACHE": str(tmp_path / "c")}, out)
    pr = list(csv.DictReader(open(out / "canonical_pairs.csv")))
    assert len(pr) == 1 and pr[0]["a"] == "M" and abs(float(pr[0]["dLL"]) - 0.2125) < 1e-4
    ps = {r["model"]: r for r in csv.DictReader(open(out / "canonical_per_series.csv"))}
    assert abs(float(ps["M"]["dLL"]) - 0.2125) < 1e-4
    # weighted coverage as a ratio of scaled counts: (0.75 * 10 + 0.25 * 3) / 10
    assert abs(int(ps["M"]["in90"]) / int(ps["M"]["n_steps"]) - 0.825) < 1e-6
    assert abs(int(ps["laplace"]["in90"]) / int(ps["laplace"]["n_steps"]) - 0.6) < 1e-6
