"""Weight rules. Each returns exposure w[t] in [0,1] to NIFTY, decided at close t from data <= t."""
import numpy as np
import pandas as pd


def buy_hold(idx): return pd.Series(1.0, index=idx)

def ma200(feat): return (feat["dist_ma200"] > 0).astype(float)          # long above 200d average, else cash

def vol_target(feat, target=0.12, cap=1.0):
    """Scale exposure so expected volatility ~ target: w = target / rv_21, capped (no leverage)."""
    return (target / feat["rv_21"]).clip(upper=cap)

def regime_soft(p_stress): return 1.0 - p_stress                         # exposure = P(calm)

def regime_hard(p_stress, thr=0.5): return (p_stress < thr).astype(float)

def regime_vol(feat, p_stress, target=0.12): return (1 - p_stress) * vol_target(feat, target)

def band(w: pd.Series, width=0.10) -> pd.Series:
    """No-trade band: only move the held weight when the target differs by more than `width`.
    Cuts turnover from noise. Path dependent but causal (uses only the past held weight)."""
    out, held = np.empty(len(w)), 0.0
    for i, x in enumerate(w.values):
        if np.isnan(x): out[i] = np.nan; continue
        if abs(x - held) > width or x in (0.0, 1.0) and x != held: held = x
        out[i] = held
    return pd.Series(out, index=w.index)
