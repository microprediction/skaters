"""The three-axis frontier: accuracy, speed and footprint, one point per model.

Replaces the two-axis frontier figure. Every coordinate is measured:

  accuracy   median per-series delta log-likelihood against laplace on the
             FRED non-price economic strata (daily, weekly, monthly), paired
             on identical series and windows, from the canonical per-step
             store (the same quantity as canonical_summary_vs_laplace.csv,
             pooled over the three strata); laplace sits at zero
  speed      milliseconds per new observation, streaming regime, from
             benchmarks/perf_results.json (one machine, CPU, 1 torch thread)
  footprint  megabytes a deployment carries: the model's weight files as
             cached from the Hub, or for laplace the published wheel (and
             the compiled core when that is the point being plotted)

Writes docs/assets/frontier3d.js, a self-contained Plotly scatter3d (data
and render code) that fills <div id="frontier3d">, plus
benchmarks/frontier3d.json for the record. The pages write their own caption.

    PYTHONPATH=src:benchmarks .venv-gifteval/bin/python benchmarks/make_frontier3d.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

STRATA = ("daily:econ", "weekly:econ", "monthly:econ")
HUB = os.path.expanduser("~/.cache/huggingface/hub")

# display name -> (store method, perf model, hub repo or None, group)
MODELS = {
    "laplace (Rust core)":    ("laplace", "laplace (Rust) k=1", None, "laplace"),
    "laplace (pure Python)":  ("laplace", "laplace (Python) k=1", None, "laplace"),
    "Timestral-209M":         ("Timestral-209M(q21)", "Timestral-209M", "mistralai--Timestral-209M", "fm"),
    "Timestral-28M":          ("Timestral-28M(q21)", "Timestral-28M", "mistralai--Timestral-28M", "fm"),
    "t0-gamma":               ("t0-gamma(q21)", "t0-gamma", "theforecastingcompany--t0-gamma", "fm"),
    "TimesFM 3.0":            ("TimesFM3(wide)", "TimesFM-3.0", "google--timesfm-3.0-pytorch", "fm"),
    "TimesFM 2.5":            ("TimesFM(wide)", "TimesFM-2.5-200M", "google--timesfm-2.5-200m-pytorch", "fm"),
    "TiRex":                  ("TiRex(wide)", "TiRex", "NX-AI--TiRex", "fm"),
    "Chronos-Bolt-small":     ("Chronos(wide)", "Chronos-Bolt-small", "amazon--chronos-bolt-small", "fm"),
    "TimeH2O-v1":             ("TimeH2O-v1(wide)", "TimeH2O-v1", "h2oai--timeh2o-v1", "fm"),
    "Chronos-2":              ("Chronos-2", "Chronos-2", "amazon--chronos-2", "fm"),
    "TiRex-2":                ("TiRex-2(wide)", "TiRex-2", "NX-AI--TiRex-2", "fm"),
    "Toto 2.0 2.5B":          ("Toto2-2.5B(wide)", "Toto 2.0 2.5B", "Datadog--Toto-2.0-2.5B", "fm"),
    "Toto 2.0 313M":          ("Toto2-313m(wide)", "Toto 2.0 313M", "Datadog--Toto-2.0-313m", "fm"),
    "TTM-R3":                 ("TTM-R3(wide)", "TTM-R3", "ibm-granite--granite-timeseries-ttm-r3", "fm"),
    "Moirai 2.0 small":       ("Moirai-2.0-small(wide)", "Moirai 2.0 small", "Salesforce--moirai-2.0-R-small", "fm"),
    "TinyCast":               ("TinyCast(wide)", "TinyCast", "raws-labs--tinycast", "fm"),
    # #355 models (timed by perf_compare's simons/ciproto/hirondel/iamtime/timessm groups)
    "Simons 297M":            ("Simons-297M(wide)", "Simons-297M", "abel-lab--Simons-297M", "fm"),
    "Simons 60M":             ("Simons-60M(wide)", "Simons-60M", "abel-lab--Simons-60M", "fm"),
    "ci-proto":               ("ci-proto(wide)", "ci-proto", "ContinuousIntelligence--ci-proto", "fm"),
    "Hirondel-7M":            ("Hirondel-7M(wide)", "Hirondel-7M", "Tncrd--Hirondel-7M", "fm"),
    "iAmTime-base":           ("iAmTime-base", "iAmTime-base", "anishsaha--iAmTime-base-forecast", "fm"),
    "TimeSSM-2.5M":           ("TimeSSM-2.5M(wide)", "TimeSSM-2.5M", "IUseAMouse--timessm-2.5m", "fm"),
    # classical rows refit every step; footprint is the installed package alone
    "AutoARIMA":              ("AutoARIMA", "ARIMA (order fixed, refit)", "pkg:statsforecast", "classical"),
    "AutoETS":                ("AutoETS", "AutoETS (refit)", "pkg:statsforecast", "classical"),
    "AutoTheta":              ("AutoTheta", "AutoTheta (refit)", "pkg:statsforecast", "classical"),
    "GARCH-t":                ("GARCH-t", "GARCH-t (refit)", "pkg:arch", "classical"),
    # the conformal baseline: the author's package, refit per forecast, in its own venv
    "CSP":                    ("CSP", "CSP", "pkg:csp_forecaster@.venv-csp", "conformal"),
    # granger (laplace++ until November 2026): the run shown on each stratum; it
    # has no daily run, so its accuracy pools weekly and monthly only (the label says so)
    "granger (weekly, monthly)": ({"weekly:econ": "learned(gpswa)", "monthly:econ": "learned(swa5)"},
                                    "laplace++ (torch) k=1", "ckpt:learned_ckpt/monthly_k1_swa5.pt", "laplace"),
}
PKG_PY = os.path.join(ROOT, ".venv-sota", "bin", "python")


def package_bytes(name):
    """Installed size of one package directory (its dependencies not counted).
    "pkg@.venv-x" measures it in that venv instead of .venv-sota."""
    import subprocess
    name, _, venv = name.partition("@")
    py = os.path.join(ROOT, venv, "bin", "python") if venv else PKG_PY
    d = subprocess.run([py, "-c", f"import {name}, os; print(os.path.dirname({name}.__file__))"],
                       capture_output=True, text=True, timeout=120).stdout.strip()
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
# Sundial and FlowState are left out: only their tight-reconstruction runs exist
# in the store, and the reconstruction study showed that nozzle, not the model,
# sets most of such a gap (Sundial reads -2.8 nats through 30 sampled paths).
OMITTED = "Sundial and FlowState are omitted: no fair-reconstruction run exists for them."
WEIGHT_EXT = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


def weight_bytes(repo):
    """Weight bytes of the one cached snapshot the arm loads (footprint.py);
    repo@revision is accepted for older entries and the revision ignored,
    since the snapshot rule there picks a single revision and format."""
    import footprint
    return footprint.weight_bytes(repo.split("@")[0])


def accuracy(store):
    """Per-series dLL vs laplace, {(study, method): [dLL, ...]}, mirroring
    summarize_canonical (per-series mean logpdf floored at -20)."""
    import summarize_canonical as sc
    out = {}
    for (study, s, m), d in store.items():
        if study not in STRATA or m == "laplace":
            continue
        bl = store.get((study, s, "laplace"))
        if bl is None or len(bl["logpdf"]) != len(d["logpdf"]):
            continue
        out.setdefault((study, m), []).append(sc._series_mean(d["logpdf"], -20.0)
                                              - sc._series_mean(bl["logpdf"], -20.0))
    return out


def accuracy_per_series(path):
    """The same {(study, method): [dLL, ...]} read from the summarizer's
    canonical_per_series.csv (CANON_PER_SERIES=1), which already holds each
    series' dLL vs laplace; no per-step store load."""
    import csv
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["study"] in STRATA and r["model"] != "laplace":
                try:
                    out.setdefault((r["study"], r["model"]), []).append(float(r["dLL"]))
                except ValueError:
                    continue
    return out


def _ckpt_path(rel):
    """A checkpoint beside this file, else beside the per-step store (a worktree
    reaches the store through a symlink and carries no checkpoints of its own)."""
    here = os.path.join(HERE, rel)
    if os.path.exists(here):
        return here
    return os.path.join(os.path.dirname(os.path.realpath(os.path.join(HERE, "preds"))), rel)


def pooled(acc, method):
    """Median and quartiles of dLL pooled over STRATA; ``method`` is a store
    method, or {stratum: method} for a model with a different run per stratum."""
    pairs = method.items() if isinstance(method, dict) else [(st, method) for st in STRATA]
    v = np.asarray([x for st, m in pairs for x in acc.get((st, m), [])], float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {"med_dll": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "n_series": int(len(v)), "win_frac": float(np.mean(v > 0))}


# classical arms timed by PERF_ARMS: footprint is the installed package, in its venv
PKG_ARMS = {"smooth-AutoMSARIMA": "pkg:smooth@.venv-smooth"}
# where a model page's one Model card link does not name every variant's weights
REPO_OVERRIDES = {"Moirai-1.1-R-small(native)": "Salesforce--moirai-1.1-R-small",
                  "Moirai-1.0-R-small(native)": "Salesforce--moirai-1.0-R-small",
                  # further sizes: the model pages link one repo per family
                  **{f"Chronos-3-{s}(q103)": f"amazon--chronos-3-{s}" for s in ("tiny", "mini", "small", "large")},
                  **{f"Timestral-{s}(q21)": f"mistralai--Timestral-{s}" for s in ("5M", "28M", "123M")},
                  **{f"Simons-{s}(wide)": f"abel-lab--Simons-{s}" for s in ("25M", "60M", "178M")},
                  **{f"Toto2-{s}(wide)": f"Datadog--Toto-2.0-{s}" for s in ("4m", "22m", "313m", "1B")},
                  "TimeH2O-v1-tiny(wide)": "h2oai--timeh2o-v1-tiny",
                  "Yug(wide)": "birlaailabs--yug"}
# Arms whose repo holds several models' weights: the bytes of the one file the arm
# loads (Hugging Face file listing, pinned revisions in arm_adapters).
FILE_BYTES = {"TS-ICL(q99)": (219150987, "tsicl-v1.ckpt"),
              "TS-ICL-v2(q99)": (353545595, "tsicl-v2.ckpt"),
              "Kumo-large-reg(q99)": (862909259, "large/regressor.pt"),
              "Kumo-small-reg(q99)": (113968523, "small/regressor.pt"),
              "Fluxa-30K(wide)": (542040, "float.weights.h5"),
              "Fluxa-30K-QAT(wide)": (549040, "qat.weights.h5"),
              "Fluxa-6K(wide)": (195696, "float.weights.h5"),
              "Fluxa-6K-QAT(wide)": (200064, "qat.weights.h5"),
              "Fit2Mix~lap": (104446, "Fit2Mix's bundled inference JSON (portfolio, experts, final model); laplace adds no weights")}
NAME_OVERRIDES = {"smooth-AutoMSARIMA": "smooth MSARIMA", "Moirai-MoE-small(native)": "Moirai-MoE small",
                  "Moirai-1.1-R-small(native)": "Moirai 1.1-R small", "Moirai-1.0-R-small(native)": "Moirai 1.0-R small",
                  "Chronos-3-tiny(q103)": "Chronos-3 (tiny)", "Chronos-3-mini(q103)": "Chronos-3 (mini)",
                  "Chronos-3-small(q103)": "Chronos-3 (small)", "Chronos-3-large(q103)": "Chronos-3 (large)",
                  "TS-ICL-v2(q99)": "TS-ICL v2", "Fit2Mix~lap": "Fit2Mix + laplace",
                  "Fluxa-30K(wide)": "Fluxa-30K", "Fluxa-6K(wide)": "Fluxa-6K",
                  "Fluxa-30K-QAT(wide)": "Fluxa-30K (QAT)", "Fluxa-6K-QAT(wide)": "Fluxa-6K (QAT)"}


def _page_meta():
    """foundation_pages.MODELS, read the way the site build reads it (no imports)."""
    src = open(os.path.join(HERE, "foundation_pages.py")).read()
    i = src.index("\nMODELS = {"); j = src.index("\n}\n", i) + 3
    return eval(src[i + len("\nMODELS = "):j], {"dict": dict, "_fixed_tight": lambda arm: ""})


def auto_points(perf, acc, have):
    """A point for every arm timed by perf_compare PERF_ARMS that has accuracy rows:
    display name and Hub repo come from the model-page metadata (its Model card
    link), so a model joins the plot once it is timed, with no list to update."""
    import re
    names, repos = {}, {}
    for m in _page_meta().values():
        repo = next((re.sub(r"^https://huggingface.co/", "", u).split("/blob/")[0].split("/tree/")[0]
                     for t, u in m.get("links", []) if "huggingface.co/" in u), None)
        for arm, lab in [(m.get("key"), "")] + list(m.get("variants", [])):
            if arm:
                names.setdefault(arm, m["name"] if arm == m.get("key") else f"{m['name']} ({lab})")
                if repo:
                    repos.setdefault(arm, repo.replace("/", "--"))
    repos.update(REPO_OVERRIDES)
    out = []
    for r in perf["rows"]:
        arm = r.get("arm")
        if not arm or arm in have or r["regime"] != "warm" or r["ms"] != r["ms"]:
            continue
        a = pooled(acc, arm)
        if a is None:
            print(f"[frontier3d] skip {arm}: no accuracy rows on {STRATA}")
            continue
        if arm in FILE_BYTES:
            mb = FILE_BYTES[arm][0] / 1e6
            foot = f"the weight file the arm loads ({FILE_BYTES[arm][1]})"
            group = "fm"
        elif arm in PKG_ARMS:
            mb = package_bytes(PKG_ARMS[arm][4:]) / 1e6
            foot = f"the installed {PKG_ARMS[arm][4:].split('@')[0]} package, dependencies not counted"
            group = "classical"
        elif arm in repos and weight_bytes(repos[arm]):
            mb = weight_bytes(repos[arm]) / 1e6
            foot = "weight files as cached from the Hub"
            group = "fm"
        else:
            print(f"[frontier3d] skip {arm}: no footprint (no cached Hub repo or package)")
            continue
        out.append({"name": NAME_OVERRIDES.get(arm, names.get(arm, arm)), "group": group, "method": arm, "ms": r["ms"],
                    "mb": mb, "footprint_how": foot, **a})
    return out


def main():
    import summarize_canonical as sc
    perf = json.load(open(os.path.join(HERE, "perf_results.json")))
    warm = {r["model"]: r["ms"] for r in perf["rows"] if r["regime"] == "warm"}
    fp = json.load(open(os.path.join(HERE, "footprint_results.json")))
    jp = os.path.join(HERE, "frontier3d.json")
    if os.environ.get("FRONTIER3D_REUSE") and os.path.exists(jp):
        # layout-only rebuild: keep the measured points, re-render the script
        prev = json.load(open(jp))
        points = prev["points"]
        for p in points:                     # sizes are cheap to re-measure; accuracy and timing are kept
            repo = MODELS.get(p["name"], (None, None, None))[2]
            if repo and ":" not in repo and weight_bytes(repo):
                p["mb"] = weight_bytes(repo) / 1e6
        print(f"[frontier3d] reusing {len(points)} points from frontier3d.json", flush=True)
    else:
        ps = os.path.join(HERE, "canonical_per_series.csv")
        if os.path.exists(ps):
            print(f"[frontier3d] accuracy from {os.path.basename(ps)}", flush=True)
            acc = accuracy_per_series(ps)
        else:
            print("[frontier3d] no canonical_per_series.csv: loading the whole per-step store "
                  "(tens of GB, about an hour) ...", flush=True)
            acc = accuracy(sc.load_all())
        points = []
    for name, (method, pmodel, repo, group) in ([] if points else MODELS.items()):
        a = pooled(acc, method) if method != "laplace" else {"med_dll": 0.0, "q25": 0.0, "q75": 0.0,
                                                              "n_series": None, "win_frac": None}
        if a is None or pmodel not in warm:
            print(f"[frontier3d] skip {name}: acc={a is not None} perf={pmodel in warm}")
            continue
        if repo and repo.startswith("pkg:"):
            mb = package_bytes(repo[4:]) / 1e6
            foot = f"the installed {repo[4:].split('@')[0]} package, dependencies not counted"
        elif repo and repo.startswith("ckpt:"):
            mb = (fp["wheel_bytes"] + os.path.getsize(_ckpt_path(repo[5:]))) / 1e6
            foot = "published wheel plus the 4,202-parameter checkpoint; runs on PyTorch, not counted"
        elif repo:
            mb = weight_bytes(repo) / 1e6
            foot = "weight files as cached from the Hub"
        elif "Rust" in name:
            mb = (fp["wheel_bytes"] + fp["fast_so_bytes"]) / 1e6
            foot = "published wheel plus the compiled core"
        else:
            mb = fp["wheel_bytes"] / 1e6
            foot = "published wheel, no dependencies"
        points.append({"name": name, "group": group, "method": method if isinstance(method, str) else "granger", "ms": warm[pmodel],
                       "mb": mb, "footprint_how": foot, **a})
    if not os.environ.get("FRONTIER3D_REUSE"):
        points += auto_points(perf, acc, {p["method"] for p in points})
    # the plot's floor is the conformal baseline: anything scoring below CSP is left off
    # (named in the caption) so the models worth comparing are not squeezed together
    csp = next((p for p in points if p["group"] == "conformal"), None)
    below = []
    if csp is not None:
        below = sorted(p["name"] for p in points if p["med_dll"] < csp["med_dll"])
        points = [p for p in points if p["med_dll"] >= csp["med_dll"]]
    meta = {"date": time.strftime("%Y-%m-%d"), "strata": list(STRATA), "below_csp": below,
            "perf_meta": perf.get("meta", {}), "footprint_date": fp["meta"]["date"]}
    json.dump({"meta": meta, "points": points}, open(os.path.join(HERE, "frontier3d.json"), "w"), indent=1)
    fms = [p for p in points if p["group"] == "fm"]
    lo, hi = min(p["med_dll"] for p in fms), max(p["med_dll"] for p in fms)
    lap = next(p for p in points if "Rust" in p["name"])
    n_cls = sum(p["group"] == "classical" for p in points)
    lightest_fm = min(fms, key=lambda p: p["mb"])
    fastest_fm = min(fms, key=lambda p: p["ms"])
    n_pairs = min(p["n_series"] for p in fms)
    n_max = max(p["n_series"] for p in fms)
    # The pages carry a one-line caption of their own; these notes are printed for the record.
    notes = (f"Accuracy is the median per-series Δ log-likelihood against laplace on the FRED "
               f"non-price economic strata (daily, weekly, monthly; {n_pairs:,} to {n_max:,} paired series "
               f"per model). The {len(fms)} foundation models span {lo:+.2f} to {hi:+.2f} nats around "
               f"laplace's zero. The lightest of them ({lightest_fm['name']}, {lightest_fm['mb']:.1f} MB) carries "
               f"{lightest_fm['mb'] / lap['mb']:,.{1 if lightest_fm['mb'] < 10 * lap['mb'] else 0}f}× "
               f"laplace's bytes and the fastest takes {fastest_fm['ms'] / lap['ms']:,.0f}× as long "
               f"per new observation. Speed is one machine, CPU, streaming regime "
               f"(benchmarks/perf_results.json); footprint is the weight files as cached "
               f"({meta['date']}). "
               + (f"The {n_cls} classical models refit at every step; their footprint is the "
                  f"installed package without its dependencies. " if n_cls else "")
               + ("granger has no daily run, so its accuracy pools weekly and monthly only. "
                  if any("granger" in p["name"] for p in points) else "")
               + OMITTED)
    js = f"""// generated by benchmarks/make_frontier3d.py on {meta['date']}; do not edit by hand
(function () {{
  var P = {json.dumps(points)};
  function fmtMB(mb) {{ return mb < 1 ? (mb * 1000).toFixed(0) + ' KB' : mb < 1000 ? mb.toFixed(0) + ' MB' : (mb / 1000).toFixed(1) + ' GB'; }}
  function fmtMS(ms) {{ return ms < 1 ? (ms * 1000).toFixed(0) + ' \\u00b5s' : ms.toFixed(1) + ' ms'; }}
  function trace(group, color, symbol) {{
    var pts = P.filter(function (p) {{ return p.group === group; }});
    return {{
      type: 'scatter3d', mode: 'markers+text', name: group === 'laplace' ? 'laplace and granger' : group === 'classical' ? 'classical, refit every step' : group === 'conformal' ? 'conformal (CSP)' : 'foundation models',
      x: pts.map(function (p) {{ return p.mb; }}), y: pts.map(function (p) {{ return p.ms; }}),
      z: pts.map(function (p) {{ return p.med_dll; }}),
      text: pts.map(function (p) {{ return p.name; }}), textposition: 'top center',
      textfont: {{ size: 11, color: '#333' }},
      marker: {{ size: group === 'laplace' ? 9 : 7, color: color, symbol: symbol, opacity: 0.95, line: {{ width: 1, color: '#fff' }} }},
      hovertext: pts.map(function (p) {{
        return '<b>' + p.name + '</b><br>' + fmtMB(p.mb) + ' (' + p.footprint_how + ')<br>' + fmtMS(p.ms) +
          ' per new observation<br>' + (p.n_series ? ('median \\u0394LL ' + (p.med_dll >= 0 ? '+' : '') + p.med_dll.toFixed(3) +
          ' nats, IQR ' + p.q25.toFixed(2) + ' to ' + p.q75.toFixed(2) + ', ' + p.n_series.toLocaleString() + ' paired series') : 'the baseline, 0 by definition');
      }}), hoverinfo: 'text'
    }};
  }}
  var mbs = P.map(function (p) {{ return Math.log10(p.mb); }}), mss = P.map(function (p) {{ return Math.log10(p.ms); }});
  var zs = P.map(function (p) {{ return p.med_dll; }});
  var z0 = Math.min.apply(null, zs) - 0.03, z1 = Math.max.apply(null, zs) + 0.03;
  // a stem from the floor to each point, so the (footprint, speed) position reads at a glance
  var sx = [], sy = [], sz = [];
  P.forEach(function (p) {{ sx.push(p.mb, p.mb, null); sy.push(p.ms, p.ms, null); sz.push(z0, p.med_dll, null); }});
  var stems = {{ type: 'scatter3d', mode: 'lines', x: sx, y: sy, z: sz, line: {{ color: '#b9b9c6', width: 2 }},
    hoverinfo: 'skip', showlegend: false }};
  var x0 = Math.min.apply(null, mbs) - 0.4, x1 = Math.max.apply(null, mbs) + 0.4;
  var y0 = Math.min.apply(null, mss) - 0.4, y1 = Math.max.apply(null, mss) + 0.4;
  // the laplace plane: z = 0 across the whole footprint x speed floor
  var plane = {{ type: 'surface', x: [Math.pow(10, x0), Math.pow(10, x1)], y: [Math.pow(10, y0), Math.pow(10, y1)],
    z: [[0, 0], [0, 0]], showscale: false, opacity: 0.12, colorscale: [[0, '#1a8c4a'], [1, '#1a8c4a']],
    hoverinfo: 'skip', name: 'laplace level' }};
  // the CSP plane: the conformal baseline's level, a floor most models sit above
  var csp = P.filter(function (p) {{ return p.group === 'conformal'; }})[0];
  var cspPlane = csp ? {{ type: 'surface', x: plane.x, y: plane.y, z: [[csp.med_dll, csp.med_dll], [csp.med_dll, csp.med_dll]],
    showscale: false, opacity: 0.14, colorscale: [[0, '#e3b505'], [1, '#e3b505']], hoverinfo: 'skip', name: 'CSP level' }} : null;
  // the granger plane: the trained laplace's level
  var gr = P.filter(function (p) {{ return p.name.indexOf('granger') === 0; }})[0];
  var grPlane = gr ? {{ type: 'surface', x: plane.x, y: plane.y, z: [[gr.med_dll, gr.med_dll], [gr.med_dll, gr.med_dll]],
    showscale: false, opacity: 0.12, colorscale: [[0, '#5cc98a'], [1, '#5cc98a']], hoverinfo: 'skip', name: 'granger level' }} : null;
  // zoom by narrowing the vertical range, not by moving the camera, so the axes stay in view
  function zr(lo, hi) {{ return {{ 'scene.zaxis.range': [lo, hi] }}; }}
  var zoomMenu = [{{ type: 'buttons', direction: 'right', x: 1, xanchor: 'right', y: 1.0, yanchor: 'top',
    pad: {{ t: 4, r: 4 }}, showactive: true, font: {{ size: 12 }},
    buttons: [
      {{ label: 'All', method: 'relayout', args: [zr(z0, z1)] }},
      {{ label: 'Above -0.1', method: 'relayout', args: [zr(-0.1, z1)] }},
      {{ label: 'Near laplace (\\u00b10.06)', method: 'relayout', args: [zr(-0.06, Math.max(0.06, z1))] }}
    ] }},
    // camera distance by tap, for phones where pinch-zoom on a 3-D scene is unreliable
    {{ type: 'buttons', direction: 'right', x: 0, xanchor: 'left', y: 0, yanchor: 'bottom',
      pad: {{ b: 4, l: 4 }}, showactive: true, font: {{ size: 12 }},
      buttons: [1, 0.7, 0.5].map(function (f, i) {{
        return {{ label: ['Wide', 'Closer', 'Closest'][i], method: 'relayout',
                  args: [{{ 'scene.camera.eye': {{ x: 1.8 * f, y: -1.45 * f, z: 0.42 * f }} }}] }};
      }}) }}];
  var layout = {{
    updatemenus: zoomMenu,
    margin: {{ l: 0, r: 0, t: 10, b: 0 }}, height: Math.max(640, Math.round(window.innerHeight * 0.82)), showlegend: true,
    legend: {{ x: 0, y: 1, orientation: 'h', font: {{ size: 12 }} }},
    paper_bgcolor: 'rgba(0,0,0,0)',
    scene: {{
      xaxis: {{ title: 'footprint (MB, log)', type: 'log', range: [x0, x1], gridcolor: '#e4e4e4' }},
      yaxis: {{ title: 'ms per new observation (log)', type: 'log', range: [y0, y1], gridcolor: '#e4e4e4' }},
      zaxis: {{ title: '\\u0394 log-likelihood vs laplace (nats)', range: [z0, z1], gridcolor: '#e4e4e4', zeroline: true, zerolinecolor: '#1a8c4a' }},
      camera: {{ eye: {{ x: 1.8, y: -1.45, z: 0.42 }} }},
      aspectmode: 'manual', aspectratio: {{ x: 1.5, y: 1.0, z: 0.8 }}
    }}
  }};
  function render() {{
    var el = document.getElementById('frontier3d');
    if (!el || typeof Plotly === 'undefined') return;
    var traces = [plane, stems, trace('fm', '#8f84ff', 'circle'), trace('classical', '#e09b2d', 'square'), trace('laplace', '#1a8c4a', 'diamond')];
    if (csp) traces.splice(1, 0, cspPlane), traces.push(trace('conformal', '#e3b505', 'cross'));
    if (gr) traces.splice(1, 0, grPlane);
    Plotly.newPlot(el, traces, layout,
      {{ displayModeBar: true, displaylogo: false, responsive: true, scrollZoom: true, modeBarButtons: [['resetCameraDefault3d', 'orbitRotation', 'pan3d', 'zoom3d']] }});
  }}
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', render); else render();
}})();
"""
    open(os.path.join(ROOT, "docs", "assets", "frontier3d.js"), "w").write(js)
    for p in points:
        print(f"  {p['name']:24s} {p['mb']:10.2f} MB {p['ms']:9.4f} ms  dLL {p['med_dll']:+.3f}  n={p['n_series']}")
    print("[frontier3d] wrote docs/assets/frontier3d.js and benchmarks/frontier3d.json")
    print("[frontier3d] notes: " + notes)


if __name__ == "__main__":
    main()
