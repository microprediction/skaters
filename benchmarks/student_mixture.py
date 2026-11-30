"""Score a finite mixture of location-scale Student-t laws on the observed scale."""
import numpy as np
from scipy import integrate, optimize, special


class StudentMixture:
    def __init__(self, weights, df, loc, scale):
        w, self.df, self.loc, self.scale = (np.atleast_1d(np.asarray(x, dtype=float))
                                            for x in (weights, df, loc, scale))
        if not (w.shape == self.df.shape == self.loc.shape == self.scale.shape
                and w.ndim == 1 and np.isfinite([w, self.df, self.loc, self.scale]).all()
                and (w >= 0).all() and w.sum() > 0 and (self.df > 1).all() and (self.scale > 0).all()):
            raise ValueError("invalid Student-t mixture parameters or undefined first moment")
        self.w = w / w.sum()
        self.mean = float(self.w @ self.loc)
        active = self.w > 0
        if np.any(self.df[active] <= 2):
            # Float32 Toto can issue df exactly 2. The log score and CRPS still exist.
            self.std = np.inf
        else:
            variance = self.scale[active]**2 * self.df[active] / (self.df[active] - 2)
            self.std = float(np.sqrt(self.w[active] @ (variance + (self.loc[active] - self.mean)**2)))
        self._log_norm = -0.5 * np.log(self.df) - special.betaln(0.5, self.df / 2)

    def _log_t(self, z):
        return self._log_norm - 0.5 * (self.df + 1) * np.log1p(z**2 / self.df)

    def logpdf(self, y):
        lp = self._log_t((y - self.loc) / self.scale) - np.log(self.scale)
        return float(special.logsumexp(lp, b=self.w))

    def cdf(self, y):
        return float(self.w @ special.stdtr(self.df, (y - self.loc) / self.scale))

    def quantile(self, p):
        # Component quantiles bracket the mixture quantile, even in a remote tail.
        ends = self.loc + self.scale * special.stdtrit(self.df, p)
        lo, hi = float(ends.min()), float(ends.max())
        if lo == hi:
            return lo
        # Solve in a unit interval so a fixed tolerance works on tiny change series.
        if self.cdf(lo) >= p:
            return lo
        if self.cdf(hi) <= p:
            return hi
        unit = optimize.brentq(lambda t: self.cdf(lo + t * (hi - lo)) - p, 0., 1.)
        return lo + (hi - lo) * unit

    def crps(self, y):
        # Energy form: E|X-y| minus half the mean pairwise distance.
        z = (y - self.loc) / self.scale
        abs_dev = self.scale * (z * (2 * special.stdtr(self.df, z) - 1)
                                + 2 * (self.df + z**2) * np.exp(self._log_t(z)) / (self.df - 1))
        if len(self.w) == 1:
            df = self.df[0]
            half_distance = (2 * self.scale[0] * np.sqrt(df) / (df - 1)
                             * np.exp(special.betaln(0.5, df - 0.5) - 2 * special.betaln(0.5, df / 2)))
        else:
            # E|X-X'|/2 = integral F(x)(1-F(x)) dx. Compute both tails directly.
            # Normalize x and split at component centers to resolve separated modes.
            width = float(self.w @ (self.scale + abs(self.loc - self.mean)))
            centers = (self.loc - self.mean) / width
            scales = self.scale / width

            def integrand(x):
                t = (x - centers) / scales
                return (self.w @ special.stdtr(self.df, t)) * (self.w @ special.stdtr(self.df, -t))

            edges = np.r_[-np.inf, np.unique(centers), np.inf]
            half_distance = width * sum(integrate.quad(integrand, a, b, epsabs=1e-9)[0]
                                        for a, b in zip(edges[:-1], edges[1:]))
        return float(self.w @ abs_dev - half_distance)
