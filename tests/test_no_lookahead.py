"""Guard against look-ahead: a feature at date t must not change if data after t changes."""
import numpy as np, pandas as pd, pytest
from src.features import build_features


def synthetic(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    p = 100 * np.exp(np.cumsum(rng.normal(3e-4, 0.01, n)))
    df = pd.DataFrame({"nifty": p, "nifty_high": p * 1.005, "nifty_low": p * 0.995,
                       "vix": 15 + rng.normal(0, 2, n).cumsum() * 0.1 + 10,
                       "usdinr": 60 * np.exp(np.cumsum(rng.normal(0, 0.003, n))),
                       "spx": 2000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
                       "us10y": 2 + rng.normal(0, 0.03, n).cumsum() * 0.1}, index=idx)
    return df


@pytest.mark.parametrize("cut", [300, 500, 750])
def test_features_at_t_ignore_future(cut):
    df = synthetic()
    full = build_features(df)
    # 1) truncation: computing on data up to `cut` gives identical rows up to `cut`
    trunc = build_features(df.iloc[: cut + 1])
    pd.testing.assert_frame_equal(full.iloc[: cut + 1], trunc)
    # 2) corruption: wildly change everything AFTER `cut`; rows up to `cut` must not move
    bad = df.copy()
    bad.iloc[cut + 1:] = bad.iloc[cut + 1:] * 7.3 + 11
    corrupted = build_features(bad)
    pd.testing.assert_frame_equal(full.iloc[: cut + 1], corrupted.iloc[: cut + 1])


def test_test_can_detect_leakage():
    """Sanity check of the test itself: a deliberately leaky feature must be caught."""
    df = synthetic()
    leaky = lambda d: np.log(d["nifty"]).shift(-5) - np.log(d["nifty"])
    a = leaky(df).iloc[:400]
    b = leaky(df.iloc[:401]).iloc[:400]
    assert not a.equals(b)


def test_late_series_shifted():
    from src.data import LATE_SERIES
    assert set(LATE_SERIES) == {"usdinr", "spx", "us10y"}


def test_feature_columns_contain_no_labels():
    from src.features import FEATURE_COLUMNS
    out = build_features(synthetic())
    assert list(out.columns) == FEATURE_COLUMNS           # whitelist matches builder exactly
    assert not any("fwd" in c or "label" in c for c in FEATURE_COLUMNS)
