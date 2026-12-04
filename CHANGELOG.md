# Changelog

## Unreleased

- New transform `robust_mad_standardize(window, min_periods, eps)`: standardizes
  by a sliding median and `1.4826 * MAD`, with a `Dist.affine` inverse at every
  horizon and stream-owned state. A flat window keeps the last informative
  scale instead of dividing by a floor. Not in laplace's pool. Benchmark arms
  `leaf+robust-mad` and `leaf+standardize` are registered for `run_arm.py`.
- New diagnostic `residual_variance_lens(burn_in, window, eps)`: the log ratio of
  a trailing residual variance to a reference frozen after burn-in, silent
  with `state["ready"]` False until the window is full. A
  conditioning feature with no inverse, not a conjugate transform, and not in
  laplace's pool.
- Rust and `skaters.torch` read and write the canonical state layout, so a
  checkpoint from any port resumes in any other. Rust gains a `State` trait
  (`state_to_json`, `load_state`) on every skater; `skaters-fast` writes the
  canonical layout and still reads its old serde format, and `Granger` gains
  `state_json`/`from_state_json`. `skaters.torch` exports `state_to_json`,
  `state_from_json` and `assert_plain_state`; its state lost its deques and
  sets and has Python's keys. `parity/gen_resume.py` checkpoints every parity
  scenario at t = 60, 250 and 530, and Rust and torch resume them and match
  Python's next 20 predictives to 1e-6; Python resumes their checkpoints
  likewise (`parity/check_resume.py`, `tests/test_rust_resume.py`,
  `tests/test_torch_resume.py`).
- Rust and `skaters.torch` cover the rest of the Python API except
  `mahalanobis` and `zbank`: `homogenize` (with `homogenize_candidates` and
  `HomogenizedDist`), `residual_transform` (with `ResidualDiagnostics` and
  `CorrectedDist`), `dantzig`, the terminal ensemble's adaptive temperature,
  `laplace` with a custom terminal leaf, and, in torch, `granger` and the
  spec helpers. The wrapper scenarios join the main parity block, so JS, Rust
  and torch all run every scenario.
- Fix: `SplicedDist.cdf` and `logpdf` read the splice coordinate from erfc sums
  once the body's tail mass falls below 1e-8, as the quantile already did. The
  old read went through `0.5 * (1 + erf)` and plateaued in the far tail. Python,
  Torch, JavaScript and Rust share the change. Laplace's k=1 signatures are
  unchanged.
- Skater state is now plain JSON data with one documented layout
  (`docs/STATE.md`), so a Python checkpoint can be written with
  `json.dumps(state_to_json(state))` and read back with `state_from_json`.
  New exports `state_to_json`, `state_from_json`, `assert_plain_state`.
  Queues are lists, `sticky` counts are `[value, weight]` pairs, multiscale and
  period-detector tables have string keys, `zbank` keeps a list per grid point,
  and `search`/`dantzig` rebuild pool skaters from recipes instead of storing
  closures. Numerics are unchanged. Old Python checkpoints still resume.
  `tests/test_state_json.py` gates every exported skater on an exact JSON resume.
  The JS, R and Julia ports read and write the same layout.
- The JavaScript port writes the canonical state layout. Its camelCase keys
  (`tState`, `sState`, `leafState`, `leafPred`, `meanQ`, `phiUsed`) are now
  `t_state`, `s_state`, `leaf_state`, `leaf_pred`, `mean_q`, `phi_used`, and
  `terminalLeafEnsemble` state carries `adapt`. `stateFromJSON` renames the old
  keys on read, so earlier JS checkpoints still resume. A checkpoint written by
  either port resumes in the other: `tests/test_js_state_resume.py` checkpoints
  every exported skater JS has at t = 60, 250 and 530 in each direction, holds
  the next 20 outputs to 1e-6, and requires JS state to have Python's key layout.
- The JavaScript port covers the rest of the Python API: `homogenize`,
  `homogenizeCandidates`, `HomogenizedDist`, `residualTransform`,
  `ResidualDiagnostics`, `CorrectedDist`, `dantzig`, the adaptive temperature of
  `terminalLeafEnsemble` (`adaptiveTemperature`, `tempRho`, `tempBand`), and
  `laplace`'s custom terminal `leaf`. Spec `toJson` writes Python's
  `json.dumps(spec, separators=(",", ":"))` byte for byte, and `specName`
  formats floats as Python's `%.6g` does (it wrote `ema(0.00001)` for
  `ema(1e-05)`). Parity vectors gain a `wrapper_scenarios` block for these,
  which the JS checker reads; the Rust and torch gates do not read it yet.
- `PushforwardDist` gains `affine`, `shift` and `scale`, so an exact pushforward
  predictive can be wrapped by `standardize`, `seasonal_scale` and the other affine
  transforms. A negative multiplier reflects the inner law so the map stays
  increasing.
- Fix: `SplicedDist` gains `shift` and `scale`, so `ema_transform`, `seasonal_difference`,
  `seasonal_anchor` and `ou_transform` conjugated around
  `laplace` no longer raise `AttributeError` once the tail splice is live. The
  0.17.0 entry said `ema_transform` was covered by the `affine` fix; it was not.
  The JavaScript `SplicedDist` gains `affine`, `shift` and `scale` (it had none).
  Julia and R take the same fix in their own repositories.
- Fix: transforms that read mixture components no longer fail on a spliced
  predictive. `power_transform`, `yeo_johnson` and `gaussianize` emit the exact
  pushforward of the spliced law. At k > 1, `ema_transform`, `seasonal_difference`
  and `seasonal_anchor` widen the body and the GPD splice follows it. Outputs on
  Gaussian-mixture predictives are unchanged. The JavaScript port takes the same
  fix, with a new `PushforwardDist` in `pushforward.mjs`.
- Fix: `SplicedDist` quantiles deep in a tail are solved on erfc sums. Once the
  body's tail mass beyond the target falls below 1e-8, the body quantile came
  from bisection on `0.5 * (1 + erf)`, which cannot resolve a 1e-12 tail: the
  answer sat on a plateau set by the last bit of `erf`, so it differed between
  libm builds and between ports by about 1.8e-6 in x at the PIT clamp. On the
  spike stream of the signature check, a q0.999 was off by 4e4 against an
  exact value. Python, Torch, JavaScript
  and Rust share the new solve. Of laplace's k=1 signatures only `regimes_spike`
  moves, at q0.001 and q0.999, to the correct values.
- The JavaScript transform surface matches Python's: `gaussianize`,
  `seasonalScale`, `logTransform` and `flesaker` are ported, and
  `powerTransform` and `yeoJohnson` take the `exact` flag. `index.mjs` exports
  `yeoJohnson`, `logTransform` and `flesaker`, as `skaters/__init__.py` does.
  The JavaScript `erf` is now fdlibm's, with `erfc`, and the tail splice's
  normal CDF uses `erfc` as `tails.py` does. Parity vectors cover every new
  transform.
- The Rust crate and `skaters.torch` match the transform surface too. Rust
  gains `gaussianize`, `seasonal_scale`, `log_transform`, the `exact` flag
  (`power_transform_exact`, `yeo_johnson_exact`), `PushforwardDist` with
  `affine`, `shift` and `scale` (its map is serde data, so a predictive stays
  serializable), `flesaker`, and `conjugate_f`, a conjugate around any
  `Forecaster` whose inverse sees tail-spliced and pushforward predictives. The
  Rust transforms take every predictive kind through one generic inverse, with
  the Gaussian-mixture path unchanged. `skaters.torch` gains
  `TorchPushforwardDist`, the exact inverses, `log_transform`, `gaussianize`,
  `flesaker`, and the spliced handling in `ema_transform`,
  `seasonal_difference`, `seasonal_anchor`, `power_transform` and
  `yeo_johnson`; its `logpdf`, `cdf` and `quantile` differentiate through the
  map. Parity vectors add tail-spliced predictives through each
  component-reading transform and pushforwards through affine transforms, and
  every port runs every scenario.

## 0.17.0

- `skaters-fast` (the PyO3 backend) is published to PyPI for the first time, so
  `pip install "skaters[fast]"` installs it. Before this release the extra named a
  package that did not exist, and an unpinned install fell back to skaters 0.13.0
  (#372).

- Experimental forecaster `flesaker` (after Bjorn Flesaker): `laplace` on
  log(y - lower), mapped back by the exact pushforward, for series with a
  one-sided bound (default `lower=0`; `upper=` for a ceiling). Every quantile
  stays inside the bound; the state is laplace's own. An example composition,
  not settled API: it may change or move to `examples/`. New transform
  `log_transform(lower=, upper=)` underneath it. Python only. Example:
  `examples/positive_series.py`.
- Fix: `exact=True` on `yeo_johnson` / `power_transform` raised
  `AttributeError` when wrapped around `laplace` once its tail splice was
  live (the spliced predictive has no mixture components). The table window
  now falls back to the predictive's extreme quantiles. For a spliced
  predictive, `PushforwardDist` estimates moments by quantile quadrature and
  exposes a moment-matched Gaussian for mixture consumers. `log_transform`
  uses analytic maps and a log Jacobian, with quantile quadrature for CRPS
  on either side of the bound.
- Fix: `SplicedDist.affine`, so an affine transform (`standardize`, `garch`,
  `seasonal_scale`, `ema_transform`) conjugated around `laplace` no longer
  raises `AttributeError` once the GPD tail splice is live. The splice lives
  in PIT space, so only the body moves; a negative multiplier swaps the tails.
- Docs: an Examples page of runnable recipes (`docs/examples.html`, in the
  nav), and a units-and-scale note on the scope page: the transforms carry
  constants in absolute units, so keep values and steps roughly within
  1e-3 to 1e6.
- Gaussian-mixture quantiles in the stdlib, JavaScript and Rust cores use a
  scale-relative tolerance below unit scale and a 2100-step default budget
  (including forwarding wrappers), fixing tiny components and extreme separation.
  Float-resolution handling preserves historical rounding for resolved components
  where the old absolute tolerance could not stop, and handles collapsed components
  and atom jumps explicitly. Nonfinite search brackets fail explicitly. The optional
  torch port follows: `TorchDist.quantile` now delegates to the reference search,
  and `TorchSplicedDist.quantile` carries the same default budget. The R and Julia
  ports take the same change in their own repositories. The `granger` mixture
  quantile keeps its own bisection and tolerance. On the frozen k=1 signature
  streams the issued quantiles of ordinary series move by less than 5e-10 and
  log density and CDF are unchanged; the reference digests in
  `parity/laplace_k1_signatures.txt` are regenerated. Contributed by
  verityengine in #328. See `parity/QUANTILE_CONTRACT.md`.
- New forecaster `granger` (horizon 1), after Clive Granger: laplace with
  trained values for its continuous hyperparameters plus a small gate on the
  ensemble's combining weights, mixed with laplace by the Aggregating
  Algorithm, so its total log score is never more than log 4 behind laplace's
  on any series (up to floating-point rounding). Not thread-safe per instance. Pure Python (`skaters.granger`), Rust (`skaters::Granger`,
  and `skaters_fast.granger`) and JavaScript (`granger.mjs`), parity-checked
  against the torch training twin (1e-8; needs the local checkpoints) and each
  other (1e-6 gate; observed 1.5e-8 on 15 streams including missing values). Parameters per frequency ship in `skaters/granger_params`
  (monthly, weekly, hourly), exported by `benchmarks/granger_export.py`.
  `terminal_leaf_ensemble` gains an optional `gate_hook`; laplace is unchanged
  (output signatures identical).
- `skaters.torch.learned` (#297 step 2): a learned forecaster that is laplace
  at worst; shipped as `granger` (above), for which it is the training twin. Two experts, the frozen reference `laplace` and a trainable torch
  `laplace` with a state-conditioned gate added to the trunk's prequential log
  weights at the combine step (`TerminalLeafEnsemble.gate_offset`), under an
  exact density mixture weighted by undiscounted cumulative log-likelihood (the
  Aggregating Algorithm, one instance per phase `t mod h` at horizon `h`). The
  bound `sum -log q <= sum -log p_laplace - h log(pi_laplace)` holds at every
  prefix and is tested against a deliberately corrupted learned expert; at
  initialisation the model equals `laplace` to the parity gate; the forecast
  issued for `y_t` cannot depend on `y_t`; `project_()` keeps the transform
  parameters inside their valid regions after an optimizer step. Training and
  the harness arm are steps 3 and 4.
- New optional subpackage `skaters.torch` (`pip install skaters[torch]`): the
  library on `torch` tensors. Transforms, leaves (`leaf`, `crps_leaf`,
  `scale_mixture_leaf`, `garch_leaf`, ...), the ensembles, `multiscale`, the
  lattice projection, the GPD tail splice (`TorchSplicedDist`), the parade,
  the periodicity detector, `search`/`dantzig`, `spec`, and `laplace`, each
  with the reference's arithmetic in the reference's order, the continuous
  hyperparameters of transforms, leaves, ensembles and the trunk as
  `nn.Parameter`s reachable from `laplace(k).parameters()` (sub-models and
  the candidate chains' modules are registered as `ModuleList`/`ModuleDict`),
  and gradients flowing from a log score at the output through every stage.
  Pruning runs on tensors (`TorchDist.prune`: the reference's merge path on
  detached floats, merged moments as tensors), so every horizon of `laplace(k)`
  keeps its gradient past the 20-component cap. The weight recursions of the
  trunk, the Bayesian ensemble and `search` detach the carried log weight by
  default (`detach_carry=True`, one-step truncated backprop), so a streaming
  call without `torch.no_grad()` keeps a bounded graph. A deepcopy of a
  `search` state keeps pointing at the live transform modules (parameters are
  the model's, not the state's). The lattice projection's options and search's
  learning rates remain plain floats. Held to the standard parity vectors by
  `parity/check_torch.py` (every scenario, 200,900 values at 1e-6, including
  `laplace` at k=1 and k=3, the repeat-series lattice and the missing-observation
  rules) and module by module at 1e-9 in `tests/test_torch_*.py`.
  `import skaters` still does not import torch. Not ported: `gaussianize`,
  the covariance estimators (`cov/`), and the `exact=True` pushforward of the
  power transforms (the default delta inverse is ported).
- `Dist.from_dict` is now the exact inverse of `to_dict`: weights that already
  sum to one (to within 1e-9 of the compensated sum) are kept bit-for-bit
  instead of being divided by a total that is one only up to rounding, which
  moved the last bit on a fraction of mixtures and broke checkpoint/restore
  round trips. Loose weights still normalise; validation still runs. Both ports
  construct through a trusted-input path, `Dist.trusted`.
- JS port: skater state is plain data that round-trips through JSON
  bit-exactly, enforced for every exported skater by a new gate
  (`parity/roundtrip.mjs`, run from `tests/test_js_parity.py`). New exports
  `stateToJSON`, `stateFromJSON`, `assertPlainState`. `sticky` keeps its
  frequency table as an array of pairs instead of a Map; `search` keeps no
  closures in its pool (skaters are rebuilt from the recipe). Numerics are
  unchanged; parity vectors are byte-identical.
- JS port: the spliced-tail decoder is registered by a named call rather than
  a bare side-effect import, which bundlers drop under `sideEffects: false`.
  A consumer that only rehydrates checkpoints got a bundle with no spliced
  support and a restore that threw. The round-trip gate now covers it with a
  cold-start decode from `state.mjs` alone, and rejects undeclared bare
  side-effect imports. Duplicate `get length()` removed from `dist.mjs`.
- The parity check now includes a serialise, deserialise, continue cycle in
  both ports: `parity/gen_vectors.py` pickles and restores every scenario's
  state at the burn-in step and requires the restored copy to reproduce the
  original exactly before writing vectors; `parity/check.mjs` runs every
  scenario a second time with a JSON restore at the same step. A Python gate
  (`tests/test_state_roundtrip.py`) checkpoints every parity scenario through
  pickle every 50 steps and holds the restored copy to identical predictives
  and identical pickled bytes for the next 25 steps. `search` is exempt on
  the Python side: its pool still holds closures.

- `Dist` validates its inputs (#200): negative or nonfinite weights, nonfinite
  means, and negative or nonfinite stds now raise `ValueError` instead of
  producing an object whose pdf can go negative while logpdf silently ignores
  the bad component. Zero weights (softmax underflow) and zero stds (lattice
  point masses) remain legal. Validation raises rather than asserts, so it
  survives `python -O`.
- `Dist.combine` raises on a length mismatch between distributions and weights
  instead of silently zip-dropping the extras, and rejects empty input and
  nonpositive total weight.
- `Dist.quantile` expands its bracket geometrically until it contains the
  requested probability, instead of bisecting a fixed `mu +- 8 sigma` window
  and silently converging to the endpoint when a small far component put the
  true quantile outside it. `p` outside (0, 1) raises `ValueError`.
- Parity-neutral: regenerated `parity/vectors.json` is byte-identical, so no
  port is affected.

## Note for anyone upgrading from 0.14.0

0.16.0 is the first release since **0.14.0** (2026-07-24). The `v0.15.0` tag
exists in git but was never turned into a GitHub Release, so the publish
workflows never fired and neither PyPI nor npm ever served 0.15.0. Installing
0.16.0 therefore brings two releases of change: everything listed below, plus
0.15.0's additions.

### 0.15.0 (tagged 2026-08-02, never published)

- `gaussianize`: empirical Gaussianization, `z = Phi^-1(F_hat(y))`, from a
  running quantile sketch with fence-post weights
- Empirical distributional leaves
- Benchmark suite for the conformal information gap paper

Also landed after that tag and included here: `homogenize` and
`residual_transform` (#182), the online scale-mixture correction on a skater's
own residual stream, applied explicitly as `homogenize(laplace(k=1))` rather
than being part of `laplace`'s default output; and the `gaussianize`
knot-deletion and smallest-rank-displacement guards (#169).

## 0.16.0

Two user-visible behavior changes, and the first release in which the Python,
JavaScript, Rust, R and Julia ports actually agree.

### The residual cap (all five ports)

`standardize` divided the residual by the **post-update** EWMA variance, which
made the emission self-normalized:

    z = d / sqrt((1-a) v + a d^2)   =>   |z| < 1/sqrt(alpha) = 4.4721

No input could produce a residual past 4.4721. Measured on the old code, `y=100`,
`y=1000` and `y=1e6` all emitted exactly 4.4721, so a million-sigma move was
indistinguishable from a hundred-sigma one. The affine inverse was also not the
forward map's inverse, because the forward scale depended on the value being
predicted: round-tripping `y=7.5` recovered `5.996`.

It now emits against the prior variance, and the cold start scales by the first
nonzero residual so the first informative emission is ±1.

This changes every predictive. Expect small movements in both directions on
aggregate point metrics (on the GIFT-Eval leaderboard protocol at k=13,
`m4_monthly` MASE improved 1.0716 → 1.0619 while `m4_weekly` worsened
3.2377 → 3.3229). Tail and coverage results are the ones most affected, since
the cap is precisely what distorted them.

The Python fix landed on main in #169 but **after** the v0.15.0 tag, so this is
the first release to carry it in any language.

### Missing observations are now a skipped tick

A non-finite `y` (NaN or infinity) means "no observation", not a value and not an
error. Previously the outcome depended on the horizon: at `k=1` laplace returned
`mean=nan, std=0.0` and never recovered, because an EWMA fed NaN is poisoned
permanently (`mu + alpha*(nan - mu) = nan`); at `k>1` it tripped a bare
`assert w_total > 0` inside `Dist`.

Now the value never reaches the tree, the fitted state is not advanced, and the
fan is shifted so the previous tick's horizon `h+1` is returned as this tick's
`h` — the forecast ages by one step rather than relabelling a stale predictive.
After `k` consecutive gaps the longest horizon is held. `state["pit"]` and
`state["z"]` are all `None` for the tick, so a gap cannot look like a zero
residual to the anomaly layer, and `state["skipped"]` counts them.

Callers wanting loud failure should check finiteness before calling. The reverse
is not available: nothing can recover a silently corrupted state.

See the "Missing observations" section of `skaters.conventions`.

### Port parity restored

CI was red from #169 (2026-08-04) to this release: the `standardize` repair
reached Python only. The JS twin, the Rust port, the R package (published on
r-universe) and the Julia package all kept the capped version. R and Julia were
further behind still, each missing four things:

- `garch` had no mean tracking, modelling the variance of the raw value rather
  than of the deviation from a running mean, with a pure-scale inverse instead of
  an affine one
- `_ar_spectral_radius` / `_ar_stationary` were absent entirely, so an explosive
  online fit had no damping and its multi-step forecast could diverge
- `ar` and `grouped_ar` accumulated multi-step variance as `sum phi_j^2 var_{h-j}`
  instead of `sigma^2 sum psi_i^2`; successive horizons share one innovation, so
  the old form both mis-weighted and double counted it
- `seasonal_anchor` was absent entirely, leaving the candidate pool at 57 against
  Python's 60

All five ports now pass at 1e-6.

### Parity gate: two instrument fixes

The drift was invisible because the gates were lying, and both faults are fixed.

**The gates reported `ok` for failing scenarios.** The R and Julia parity scripts
printed `ok <name>` per scenario unconditionally, with the failure detail capped
at 7 lines *globally*, so a port four features behind displayed 59 `ok` lines and
one failure. The budget is now per scenario and the summary reflects the tally.

**Nothing checked the component inventory.** 105,798 numeric probes could not see
three missing candidates, because every individual transform matched to 1e-6 and
only the composed `laplace` drifted. `parity/vectors.json` now carries a
`structure` block (candidate count and full depth vector per k), asserted in all
four ports. The depth vector also pins ordering, since the ensemble aligns weights
by candidate index.

Note that `parity/vectors.json` is generated and untracked: a stale local copy
will report `PARITY OK` against a reference that no longer exists. Regenerate with
`PYTHONPATH=src python parity/gen_vectors.py` before trusting the gate. The
pytest wrapper does this for you.

### Added

- `tests/test_standardize_no_cap.py` — pins the emission contract, the
  forward/inverse pairing, and the cold-start unit emission
- `tests/test_missing_observations.py` — 11 tests covering state preservation,
  fan ageing, the leading-gap case, PIT/z reporting and an all-missing stream
- Gap scenarios in the parity vectors, so the missing-observation rule is held
  identically across ports (gaps travel as the `"nan"` sentinel, since JSON has
  no NaN literal)
