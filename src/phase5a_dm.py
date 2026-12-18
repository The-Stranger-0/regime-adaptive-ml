import numpy as np, pandas as pd
from scipy.stats import norm
F = pd.read_pickle("data/var_forecasts.pkl")
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True); nxt = f["fwd_ret_1d"]
def pin(v, p):
    q = -v; return np.where(nxt < q, (1 - p) * (q - nxt), p * (nxt - q))
def dm(a, b, lag=10):
    d = (a - b); d = d[~np.isnan(d)]; n = len(d); dm_ = d - d.mean()
    lrv = dm_ @ dm_ / n + 2 * sum((1 - k / (lag + 1)) * (dm_[k:] @ dm_[:-k]) / n for k in range(1, lag + 1))
    z = d.mean() / np.sqrt(lrv / n); return d.mean(), z, 2 * norm.sf(abs(z))
for a in (.95, .99):
    st = pd.Timestamp("2008-11-03"); ok = nxt.index >= st
    ref = pd.Series(pin(F[("regime_mixture_k2", a)], 1 - a), index=nxt.index)[ok].values
    print(f"\n{int(a*100)}%: pinball-loss difference (regime_mixture_k2 minus other); negative = regime better; Diebold-Mariano p")
    for n in ["hist_sim_500d", "EWMA_normal", "GARCH11_t", "VIX_implied_normal"]:
        o = pd.Series(pin(F[(n, a)], 1 - a), index=nxt.index)[ok].values
        m = np.isnan(ref) | np.isnan(o); d, z, p = dm(np.where(m, np.nan, ref), np.where(m, np.nan, o))
        print(f"  vs {n:20s} diff {d:+.2e}  z {z:+.2f}  p {p:.3f}")
