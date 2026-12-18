"""Walk-forward Gaussian HMM regime detection (filtered probabilities only).

HMM in words: the market is assumed to sit in one hidden state each day (e.g. calm / stressed).
Each state has its own mean and covariance for the observations; the state moves tomorrow
with probabilities given by a transition matrix. We never see the state, only the observations.

  * FILTERED probability  P(state_t | obs_1..t)      -> uses the past only (tradable)
  * SMOOTHED probability  P(state_t | obs_1..T), T>t -> uses the future (NOT tradable)
hmmlearn's predict_proba returns the SMOOTHED one, so we write our own forward pass.
"""
import warnings
import numpy as np
import pandas as pd
from src.hmm import GaussianHMM
from scipy.special import logsumexp

warnings.filterwarnings("ignore")


def make_obs(feat: pd.DataFrame) -> pd.DataFrame:
    """Observations: daily return in % and log of 21-day realised vol (both past-only)."""
    o = pd.DataFrame({"ret_pct": feat["ret_1d"] * 100, "log_rv21": np.log(feat["rv_21"])})
    return o.dropna()


def filtered_probs(model, X: np.ndarray) -> np.ndarray:
    """Forward algorithm: alpha_t = normalise( (alpha_{t-1} @ A) * emission_t ), A = transition matrix.
    Row t depends on x_1..x_t only, so it is causal (see tests)."""
    return model.filter(X)


def fit_hmm(X: np.ndarray, k: int, n_init: int = 5, seed: int = 0) -> GaussianHMM:
    """Fit with several random starts (EM finds local optima); keep best log-likelihood.
    Then relabel states by ascending return variance -> state 0 = calmest, k-1 = most stressed.
    This fixes LABEL SWITCHING: raw HMM state numbers are arbitrary and change between fits."""
    best, best_ll = None, -np.inf
    for i in range(n_init):
        m = GaussianHMM(k, n_iter=200, tol=1e-4, random_state=seed + i)
        try:
            m.fit(X, init_mode=i); ll = m.score(X)
        except Exception:
            continue
        if ll > best_ll:
            best, best_ll = m, ll
    order = np.argsort([best.covars_[i][0, 0] for i in range(k)])
    best.means_, best.covars_ = best.means_[order], best.covars_[order]
    best.startprob_ = best.startprob_[order]
    best.transmat_ = best.transmat_[np.ix_(order, order)]
    return best


def walk_forward(obs: pd.DataFrame, k=2, min_train=252, n_init=5, seed=0, return_params=False):
    """Refit at each month-end on ALL data up to that day (expanding window); apply the
    frozen parameters to the following month using the forward (filtered) pass.
    Returns (filtered probs DataFrame, per-refit parameter log)."""
    X = obs.values
    idx = obs.index
    month_end = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).last().values
    month_end = [d for d in month_end if idx.get_loc(d) + 1 >= min_train]
    P = pd.DataFrame(np.nan, index=idx, columns=[f"p{i}" for i in range(k)])
    log, prev, params = [], None, []
    for j, d in enumerate(month_end):
        e = idx.get_loc(d)                                   # last day used for fitting
        m = fit_hmm(X[: e + 1], k, n_init, seed)
        nxt = idx.get_loc(month_end[j + 1]) if j + 1 < len(month_end) else len(idx) - 1
        if nxt > e:
            P.iloc[e + 1: nxt + 1] = filtered_probs(m, X[: nxt + 1])[e + 1:]   # causal rows only
        params.append({"first": e + 1, "last": nxt, "means": m.means_.copy(), "covars": m.covars_.copy(), "A": m.transmat_.copy()})
        rec = {"refit_date": d, "n_train": e + 1}
        for i in range(k):
            rec[f"mean_ret_{i}"] = m.means_[i][0]; rec[f"vol_{i}"] = np.sqrt(m.covars_[i][0, 0])
            rec[f"stay_{i}"] = m.transmat_[i, i]
        # stability: do this fit and the previous fit agree on the last 252 days' regime?
        if prev is not None:
            w = slice(max(0, e - 251), e + 1)
            a = filtered_probs(prev, X[: e + 1])[w].argmax(1); b = filtered_probs(m, X[: e + 1])[w].argmax(1)
            rec["agree_prev"] = float((a == b).mean())
        prev = m
        log.append(rec)
    if return_params: return P, pd.DataFrame(log).set_index("refit_date"), params
    return P, pd.DataFrame(log).set_index("refit_date")


def full_sample(obs: pd.DataFrame, k=2, n_init=5, seed=0):
    """The CHEATING version: fit on all data, return smoothed (forward-backward) probabilities."""
    m = fit_hmm(obs.values, k, n_init, seed)
    return pd.DataFrame(m.predict_proba(obs.values), index=obs.index,
                        columns=[f"p{i}" for i in range(k)]), m
