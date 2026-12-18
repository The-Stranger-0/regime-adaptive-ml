"""Backtest engine and performance metrics.

Timing convention (no look-ahead): weight w[t] is decided at the CLOSE of day t using data <= t
and earns the return from close t to close t+1.  `delay=d` shifts execution d extra days
(w_eff[t] = w[t-d]) to mimic trading at a later price than the signal price.
Cash earns `rf` (annual, assumed flat) per day.  Costs are charged on |w_eff[t] - w_eff[t-1]|.
Simplification: weights are not drifted by within-period returns (small effect, same for all).
"""
import numpy as np
import pandas as pd
from .costs import CostModel

TD = 252


def run(w: pd.Series, px: pd.Series, rv: pd.Series, cost: CostModel, delay: int = 0, rf: float = 0.05):
    """Return DataFrame of daily gross/net returns, effective weight and turnover."""
    w = w.reindex(px.index)
    wk = w.shift(delay).fillna(0.0)
    rn = px.shift(-1) / px - 1                           # return earned by a position held at close t
    gross = wk * rn + (1 - wk) * rf / TD
    turn = wk.diff().abs().fillna(wk.abs())              # first day pays to establish the position
    c = turn * cost.bps(rv) / 1e4
    out = pd.DataFrame({"w": wk, "gross": gross, "turnover": turn, "cost": c, "net": gross - c})
    return out.iloc[:-1]                                  # last day has no next return


def metrics(r: pd.Series, w: pd.Series = None, turnover: pd.Series = None, rf: float = 0.05) -> dict:
    r = r.dropna(); n = len(r)
    ex = r - rf / TD
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    down = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    m = {"CAGR": eq.iloc[-1] ** (TD / n) - 1,
         "Vol": r.std() * np.sqrt(TD),
         "Sharpe": ex.mean() / ex.std() * np.sqrt(TD),
         "Sortino": ex.mean() / down * np.sqrt(TD) if down > 0 else np.nan,
         "MaxDD": dd.min()}
    if turnover is not None: m["Turnover/yr"] = turnover.reindex(r.index).sum() / n * TD
    if w is not None:
        inm = w.reindex(r.index) > 0.01
        m["HitRate"] = (r[inm] > 0).mean() if inm.any() else np.nan
        m["AvgExposure"] = w.reindex(r.index).mean()
    return m


def breakeven_bps(w, px, rv, ref_net: pd.Series, delay=0, rf=0.05, hi=300.0):
    """Flat one-way cost (bps) at which the strategy's net Sharpe falls to that of `ref_net`."""
    target = metrics(ref_net, rf=rf)["Sharpe"]
    f = lambda b: metrics(run(w, px, rv, CostModel("be", b), delay, rf)["net"].loc[ref_net.index], rf=rf)["Sharpe"] - target
    if f(0) <= 0: return 0.0                              # does not beat the reference even for free
    if f(hi) > 0: return np.inf
    lo, h = 0.0, hi
    for _ in range(40):
        mid = (lo + h) / 2
        lo, h = (mid, h) if f(mid) > 0 else (lo, mid)
    return (lo + h) / 2
