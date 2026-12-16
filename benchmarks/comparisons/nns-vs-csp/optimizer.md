# Choosing the NNS regression method at each forecast origin

For a benchmark of adaptive NNS forecasting, use `NNS.ARMA.optim` on every
eligible series at every forecast origin. Keep `NNS.ARMA(method = "lin")`
as a control. The [CSP](README.md) and [laplace](../laplace-vs-nns/README.md)
tables report the fixed linear control and its automatic-period variant.
Neither table contains optimizer results.

## Why this matters even at one step

The [R adapter](../../opponents.py) makes two separate decisions. It supplies
or detects a seasonal period, then uses linear regression on each phase’s
history. The `auto` suffix changes only the first decision. A comparison of
always using `"lin"` with always using `"nonlin"` cannot tell us how well
a rule that selects between them from past observations will forecast.

With `lin.only = FALSE`, the optimizer compares linear, nonlinear and
combined forecasts on a chronological validation block. Even with a single
supplied period it can change the regression method, shrinkage and smoothing.
With multiple candidate periods it can also select combinations and weights.
The default `linear.approximation = TRUE` uses a linear search to screen
period combinations while still allowing all three regression methods.

`h = 1` requests one **future** forecast. The internal validation block can
contain many **past** observations. For example, with 500 observed changes,
the default split uses the first 400 to fit candidates and the next 100 to
select a specification. The selected specification is refit using the 500
observations to forecast change 501. The realized change 501 plays no role
in selection. Validation adds computation and can overfit, so report its
out-of-sample effect separately.

## How to compare the methods

Use the same period information for both fits when isolating method
selection. Take the period from the [corpus configuration](../../corpus.py).
A supplied period is a lag in observations. The optional `modulo` argument
to `NNS.seas` constrains a period search and serves a different purpose.

| Series | Supplied period in observations |
|---|---:|
| Daily FRED | 5 |
| Weekly FRED | 52 |
| Monthly FRED | 12 |
| M4 hourly | 24 |

The published runs used R NNS 13.0. For a new comparison, run the linear
control and optimizer in the same language with the same package version.
The examples below illustrate the point-forecast step. The existing
benchmark commands still use the R adapter.

### Python

[ovvo-nns 2.5.0](https://pypi.org/project/ovvo-nns/) lets the Python
benchmark call `nns_arma_optim` directly, without starting R. Install it
in the benchmark environment with Python 3.11 or newer.

```bash
python -m pip install "ovvo-nns==2.5.0"
```

The distribution is named `ovvo-nns` and the import is `nns`. Pass only the
observed changes in `win` and the supplied period in `m`. For a separate
automatic search, pass `m=None` to this helper.

```python
import numpy as np
from nns import nns_arma_optim, nns_seas

def nns_optim_step(win, m):
    y = np.asarray(win, dtype=float)
    k = int(0.8 * len(y))
    periods = [m] if m is not None else nns_seas(y[:k], plot=False)["periods"]
    fit = nns_arma_optim(
        y, h=1, training_set=k, seasonal_factor=periods,
        negative_values=True, lin_only=False, linear_approximation=True,
        ncores=1, pred_int=None, print_trace=False, plot=False,
    )
    if len(fit["results"]) != 1 or not np.isfinite(fit["results"][0]):
        raise ValueError("Expected one finite forecast")
    return {
        "point": float(fit["results"][0]), "method": fit["method"],
        "periods": fit["periods"], "shrink": fit["shrink"],
        "smooth": fit["nns.regress"],
    }
```

Use `nns_optim_step(win, m)["point"]` for the next forecast. For the fixed
linear control, use `nns_arma` from the same Python release with
`method="lin"`, `h=1`, `seasonal_factor=m` and `negative_values=True`.
[Version 2.5.0 targets R NNS 14.2](https://github.com/OVVO-Financial/NNS-python/blob/7cc124f28fa9f0d020697c8375c51d9035b7a74f/sync/nns_source.json).
Label Python results separately from the historical R runs.

### R

The following example uses the [NNS 14.3.1 interface](https://github.com/OVVO-Financial/NNS/blob/90ee1b8a0f80be579512f151f53a5d12cfc9e6ba/R/ARMA_optim.R).
Pass `m = NULL` to the helper for a separate automatic search.

```r
# win contains only the changes observed through the current origin.
# Supply the arm's period as m. Use NULL for a separate period search.
nns_optim_step <- function(win, m) {
  k <- floor(0.8 * length(win))
  periods <- if (is.null(m)) {
    NNS::NNS.seas(win[seq_len(k)], plot = FALSE)$periods
  } else {
    m
  }

  fit <- NNS::NNS.ARMA.optim(
    variable = win, h = 1L, training.set = k,
    seasonal.factor = periods, negative.values = TRUE,
    lin.only = FALSE, linear.approximation = TRUE,
    ncores = 1L, pred.int = NULL, print.trace = FALSE, plot = FALSE
  )
  stopifnot(length(fit$results) == 1L, is.finite(fit$results[1L]))
  list(point = as.numeric(fit$results[1L]), method = fit$method,
       periods = fit$periods, shrink = fit$shrink, smooth = fit$nns.regress)
}
```

### Scoring either implementation

1. For the supplied-period comparison, pass the same `m` to both fits. For
   a separate automatic search, use `None` in Python or `NULL` in R. Derive candidates
   from the inner training block only. This search also changes the period
   policy, so label it separately from the fixed-period comparison.
2. Call the helper during warm-up and scoring using the same rolling history
   as the control. Use the returned `point` for the next forecast. The
   optimizer's validation forecasts and errors describe its internal holdout.
3. Maintain a separate pool of realized one-step errors per method and series.
   Use the existing 120-step warm-up and at most 400 past errors. Build the
   quantiles around the point, score the distribution, then append the
   realized error. Keep the same scorer for every method.
4. Record selected methods, periods, runtime and any failed or ineligible
   fits. Never silently substitute the linear control. Compare CRPS and log
   scores on matching series and forecast origins, report coverage by arm,
   and keep the historical rows intact.

See the [NNS forecasting vignette](https://github.com/OVVO-Financial/NNS/blob/90ee1b8a0f80be579512f151f53a5d12cfc9e6ba/vignettes/NNSvignette_09_Forecasting.Rmd)
for the selection objective and additional examples.
