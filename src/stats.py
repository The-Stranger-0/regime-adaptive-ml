"""Significance tools: stationary block bootstrap of a Sharpe difference, PSR and DSR.

Why a BLOCK bootstrap: daily returns are not independent (volatility clusters, trends), so
resampling single days destroys that dependence and gives CIs that are too narrow. We resample
blocks of consecutive days (Politis-Romano stationary bootstrap: block lengths are geometric with
mean `block`) and use the SAME resampled dates for both strategies, preserving their pairing.
"""
import numpy as np
from scipy.stats import norm, skew, kurtosis

TD = 252
EULER = 0.5772156649015329


def sharpe(ex): return ex.mean() / ex.std(ddof=1) * np.sqrt(TD)


def stationary_indices(n, block, rng):
    idx = np.empty(n, dtype=np.int64); i = rng.integers(n)
    for t in range(n):
        idx[t] = i
        i = rng.integers(n) if rng.random() < 1 / block else (i + 1) % n
    return idx


def bootstrap_sharpe_diff(a, b, rf=0.05, block=20, n_boot=5000, seed=0):
    """a, b: daily return arrays (same dates). Returns observed diff, 95% CI, and one-sided p-value
    P(diff <= 0) from the bootstrap distribution centred on the observation (percentile method)."""
    a, b = np.asarray(a) - rf / TD, np.asarray(b) - rf / TD
    rng = np.random.default_rng(seed); n = len(a)
    obs = sharpe(a) - sharpe(b)
    d = np.empty(n_boot)
    for k in range(n_boot):
        ix = stationary_indices(n, block, rng); d[k] = sharpe(a[ix]) - sharpe(b[ix])
    return {"diff": obs, "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5),
            "p_le_0": float((d <= 0).mean()), "se": d.std()}


def psr(ex, sr_star=0.0):
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado): P(true SR > sr_star) given sample length,
    skewness and kurtosis of the returns. Works in per-period (daily) units."""
    ex = np.asarray(ex); T = len(ex); s = ex.mean() / ex.std(ddof=1)
    g3, g4 = skew(ex), kurtosis(ex, fisher=False)
    return norm.cdf((s - sr_star) * np.sqrt(T - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2))


def expected_max_sharpe(var_sr, n_trials):
    """Expected maximum of n_trials Sharpe ratios when the true SR is 0 (per-period units)."""
    return np.sqrt(var_sr) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * np.e)))


def dsr(ex, trial_sr_daily, n_trials):
    """Deflated Sharpe Ratio = PSR against the best Sharpe you'd expect from n_trials pure-noise strategies."""
    sr0 = expected_max_sharpe(np.var(trial_sr_daily, ddof=1), n_trials)
    return psr(ex, sr0), sr0 * np.sqrt(TD)
