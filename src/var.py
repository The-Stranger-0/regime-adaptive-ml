"""One-day-ahead Value-at-Risk (VaR) models and backtests.

VaR at level a (e.g. 99%): the loss L such that P(next-day return < -L) = 1 - a.
A model is CALIBRATED if returns breach it about (1-a) of the time AND breaches are not clustered.
All forecasts at row t use data up to t only; they forecast the return of day t+1.
"""
import numpy as np, pandas as pd
from scipy.stats import norm, chi2
from scipy.optimize import brentq


# ---------- tests ----------
def kupiec(hits, p):
    """Kupiec proportion-of-failures test of unconditional coverage. H0: breach prob = p.
    LR = -2 ln[ p^x (1-p)^(n-x) / (phat^x (1-phat)^(n-x)) ] ~ chi2(1)."""
    n, x = len(hits), int(hits.sum()); ph = x / n
    ll0 = x * np.log(p) + (n - x) * np.log(1 - p)
    ll1 = (x * np.log(ph) if x else 0) + ((n - x) * np.log(1 - ph) if x < n else 0)
    lr = -2 * (ll0 - ll1); return lr, chi2.sf(lr, 1)


def christoffersen_ind(hits):
    """Independence test: is P(breach today | breach yesterday) = P(breach today | no breach yesterday)?  ~ chi2(1)."""
    h = np.asarray(hits).astype(int); a, b = h[:-1], h[1:]
    n00, n01 = ((a == 0) & (b == 0)).sum(), ((a == 0) & (b == 1)).sum()
    n10, n11 = ((a == 1) & (b == 0)).sum(), ((a == 1) & (b == 1)).sum()
    def ll(p, n_no, n_yes): return (n_yes * np.log(p) if n_yes else 0) + (n_no * np.log(1 - p) if n_no else 0)
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return lr, chi2.sf(max(lr, 0), 1)


def evaluate(ret, var, a):
    """ret: realised next-day log returns; var: positive loss forecasts. Returns calibration summary."""
    ok = ret.notna() & var.notna(); r, v = ret[ok], var[ok]
    hits = (r < -v).astype(int).values; p = 1 - a
    luc, puc = kupiec(hits, p); lind, pind = christoffersen_ind(hits)
    lcc = luc + lind
    q = -v.values   # pinball (quantile) loss at level p for the return quantile -v
    loss = np.mean(np.where(r.values < q, (1 - p) * (q - r.values), p * (r.values - q)))
    return {"n": len(r), "breaches": int(hits.sum()), "expected": round(p * len(r), 1), "rate": hits.mean(),
            "Kupiec_p": puc, "Indep_p": pind, "CondCov_p": chi2.sf(lcc, 2), "avg_VaR": v.mean(), "pinball": loss}


# ---------- forecasters (each returns a Series of positive loss numbers, indexed by forecast date t) ----------
def var_hist(r, a, window=500, min_n=250):
    """Historical simulation: empirical (1-a) quantile of the last `window` returns."""
    return -r.rolling(window, min_periods=min_n).quantile(1 - a)


def var_normal_vol(sigma, a, mu=0.0):
    return -(mu + norm.ppf(1 - a) * sigma)


def ewma_vol(r, lam=0.94):
    """RiskMetrics: sigma_t^2 = lam * sigma_{t-1}^2 + (1-lam) * r_t^2  (uses r up to and incl. t)."""
    s2 = r.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(s2)


def var_mixture(P, params, idx, a, k):
    """Regime-conditional VaR from the walk-forward HMM.
    q_t = P_t @ A  = predicted probability of each state TOMORROW (filtered today's probs pushed through
    the transition matrix). Next-day return ~ sum_j q_j N(mu_j, s_j^2) using the parameters in force on day t.
    VaR = minus the (1-a)-quantile of that mixture (solved numerically)."""
    out = pd.Series(np.nan, index=idx)
    for pr in params:
        mu = pr["means"][:, 0] / 100; sd = np.sqrt(pr["covars"][:, 0, 0]) / 100
        rows = range(pr["first"], pr["last"] + 1)
        for t in rows:
            q = P[t] @ pr["A"]
            f = lambda x: (q * norm.cdf((x - mu) / sd)).sum() - (1 - a)
            out.iloc[t] = -brentq(f, -1, 1)
    return out


def var_garch(r, a, dist="t", min_train=250, refit=21):
    """GARCH(1,1) with Student-t errors (arch package), parameters refit every `refit` rows on an expanding window,
    conditional-variance recursion run forward with frozen parameters (causal)."""
    from arch import arch_model
    from scipy.stats import t as tdist
    out = pd.Series(np.nan, index=r.index); x = r.dropna() * 100
    for s in range(min_train, len(x), refit):
        am = arch_model(x.iloc[:s], mean="Zero", vol="GARCH", p=1, q=1, dist=dist)
        res = am.fit(disp="off", show_warning=False)
        stop = min(s + refit, len(x))
        fm = arch_model(x.iloc[:stop], mean="Zero", vol="GARCH", p=1, q=1, dist=dist)
        cv = fm.fix(res.params).conditional_volatility      # sigma_t for each date given params (uses data <= t)
        # forecast for t+1 from row t: sigma_{t+1}^2 = omega + alpha r_t^2 + beta sigma_t^2
        w, al, be = res.params["omega"], res.params["alpha[1]"], res.params["beta[1]"]
        s_next = np.sqrt(w + al * x.iloc[:stop].pow(2) + be * cv.pow(2))
        nu = res.params.get("nu", None)
        qz = tdist.ppf(1 - a, nu) * np.sqrt((nu - 2) / nu) if nu else norm.ppf(1 - a)
        out.loc[x.index[s - 1:stop - 1]] = (-qz * s_next.iloc[s - 1:stop - 1] / 100).values
    return out
