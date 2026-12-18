"""Feature construction using ONLY information up to and including day t.

Every rolling window looks backwards. No .shift(-k), no centred windows, no full-sample
statistics (no global mean/std, no global min/max). tests/test_no_lookahead.py checks this.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    p = df["nifty"]
    r = np.log(p).diff()                      # daily log return: ln(P_t / P_{t-1})
    f = pd.DataFrame(index=df.index)
    f["ret_1d"] = r
    # realised volatility = std of daily returns over a window, annualised by sqrt(252)
    for w in (5, 21, 63):
        f[f"rv_{w}"] = r.rolling(w).std() * np.sqrt(TRADING_DAYS)
    # momentum = cumulative log return over the last w days
    for w in (21, 63, 126, 252):
        f[f"mom_{w}"] = np.log(p).diff(w)
    # drawdown = distance below the highest close seen so far (expanding max uses past only)
    f["drawdown"] = p / p.cummax() - 1
    # trend: price relative to its 200-day simple moving average
    f["dist_ma200"] = p / p.rolling(200).mean() - 1
    # Parkinson-style daily range (high-low), a volatility proxy using intraday range
    f["range_21"] = np.log(df["nifty_high"] / df["nifty_low"]).rolling(21).mean() * np.sqrt(TRADING_DAYS)
    # India VIX: level, 5-day change, and level relative to its own trailing 1-year median
    f["vix"] = df["vix"]
    f["vix_chg_5"] = df["vix"].diff(5)
    f["vix_rel"] = df["vix"] / df["vix"].rolling(252, min_periods=126).median()
    # cross-asset (already lagged one day in data.py)
    f["usdinr_mom_21"] = np.log(df["usdinr"]).diff(21)
    f["spx_mom_21"] = np.log(df["spx"]).diff(21)
    f["us10y_chg_21"] = df["us10y"].diff(21)
    return f


def forward_return(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """TARGET / realised outcome: log return from close t to close t+horizon.
    Uses the FUTURE on purpose - it is a label, never a feature."""
    return np.log(df["nifty"]).shift(-horizon) - np.log(df["nifty"])


# The ONLY columns allowed as model inputs. Labels (forward returns) are stored elsewhere / never listed here.
FEATURE_COLUMNS = ["ret_1d", "rv_5", "rv_21", "rv_63", "mom_21", "mom_63", "mom_126", "mom_252", "drawdown",
                   "dist_ma200", "range_21", "vix", "vix_chg_5", "vix_rel", "usdinr_mom_21", "spx_mom_21", "us10y_chg_21"]
