import numpy as np, pandas as pd
from src.cv import purged_walk_forward
from src.backtest import run, metrics
from src.costs import CostModel, SCENARIOS
from src.strategies import band

def test_purge_and_embargo():
    h, e = 5, 5
    for tr, te in purged_walk_forward(1000, 300, 21, h, e):
        assert tr.max() + h < te.min()                 # label window of last train row ends before test
        assert te.min() - tr.max() > h + e - 1         # gap at least horizon + embargo
        assert len(set(tr) & set(te)) == 0

def _px(n=300, seed=0):
    rng = np.random.default_rng(seed); idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(100 * np.cumprod(1 + rng.normal(5e-4, .01, n)), index=idx)

def test_position_uses_next_day_return_and_costs():
    px = _px(); rv = pd.Series(.15, index=px.index)
    w = pd.Series(1.0, index=px.index)
    o = run(w, px, rv, CostModel("t", 10, 0), rf=0.0)
    np.testing.assert_allclose(o["gross"], (px.shift(-1) / px - 1).iloc[:-1])
    assert abs(o["cost"].sum() - 10 / 1e4) < 1e-12      # buy-and-hold pays one entry only

def test_signal_cannot_see_future():
    """A weight that equals 'tomorrow is up' would be rich - delay must shift it so it cannot."""
    px = _px(); rv = pd.Series(.15, index=px.index)
    nxt_up = ((px.shift(-1) / px - 1) > 0).astype(float)
    cheat = run(nxt_up, px, rv, SCENARIOS["zero"], delay=0, rf=0)["net"].mean()
    delayed = run(nxt_up, px, rv, SCENARIOS["zero"], delay=1, rf=0)["net"].mean()
    assert cheat > 5 * abs(delayed)                      # shows the engine is sensitive to timing

def test_costs_reduce_return_and_scale_with_turnover():
    px = _px(); rv = pd.Series(.15, index=px.index)
    w = pd.Series(np.tile([0., 1.], len(px) // 2), index=px.index)
    a = run(w, px, rv, SCENARIOS["zero"])["net"].sum(); b = run(w, px, rv, SCENARIOS["flat10"])["net"].sum()
    assert b < a

def test_band_causal():
    w = pd.Series(np.random.default_rng(1).uniform(0, 1, 200))
    full = band(w); part = band(w.iloc[:120])
    pd.testing.assert_series_equal(full.iloc[:120], part)
