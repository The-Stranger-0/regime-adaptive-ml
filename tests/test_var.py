import numpy as np, pandas as pd
from src.var import kupiec, christoffersen_ind, var_hist, ewma_vol, evaluate

def test_kupiec_accepts_correct_rate_rejects_wrong():
    rng = np.random.default_rng(0)
    good = (rng.random(4000) < .01).astype(int); bad = (rng.random(4000) < .03).astype(int)
    assert kupiec(good, .01)[1] > .05 and kupiec(bad, .01)[1] < .01

def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(1); h = np.zeros(4000, int)
    for t in range(1, 4000): h[t] = rng.random() < (.4 if h[t - 1] else .01)
    assert christoffersen_ind(h)[1] < .01
    assert christoffersen_ind((rng.random(4000) < .02).astype(int))[1] > .01

def test_hist_var_causal():
    r = pd.Series(np.random.default_rng(2).normal(0, .01, 800))
    a = var_hist(r, .99); b = var_hist(r.iloc[:500], .99)
    pd.testing.assert_series_equal(a.iloc[:500], b)
    assert ewma_vol(r).iloc[:300].equals(ewma_vol(r.iloc[:300]))
