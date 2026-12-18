import numpy as np, pandas as pd
from src.regimes import fit_hmm, filtered_probs, walk_forward

def toy(n=1200, seed=1):
    rng = np.random.default_rng(seed); s = 0; xs = []
    for _ in range(n):
        if rng.random() < (0.03 if s == 0 else 0.08): s = 1 - s
        xs.append([rng.normal(0.05, 0.8) if s == 0 else rng.normal(-0.1, 2.5), 0.0])
    X = np.array(xs); X[:, 1] = np.log(pd.Series(X[:, 0]).rolling(21, min_periods=1).std().fillna(1) + .1)
    return pd.DataFrame(X, index=pd.bdate_range("2010-01-01", periods=n), columns=["ret_pct", "log_rv21"])

def test_states_ordered_by_vol():
    m = fit_hmm(toy().values, 2, n_init=2)
    assert m.covars_[0][0, 0] < m.covars_[1][0, 0]

def test_filtered_is_causal():
    o = toy(); m = fit_hmm(o.values, 2, n_init=2)
    a = filtered_probs(m, o.values)[:700]
    b = filtered_probs(m, o.values[:700])
    np.testing.assert_allclose(a, b, atol=1e-9)           # future data must not change the past
    sm = m.predict_proba(o.values)[:700]
    assert np.abs(sm - a).max() > 1e-3                    # smoothed DOES differ (uses future)

def test_walk_forward_ignores_future():
    o = toy(900)
    P1, _ = walk_forward(o, 2, min_train=300, n_init=2)
    cut = P1.dropna().index[200]
    o2 = o.copy(); o2.loc[o2.index > cut] *= 5.0          # wreck everything after `cut`
    P2, _ = walk_forward(o2, 2, min_train=300, n_init=2)
    pd.testing.assert_frame_equal(P1.loc[:cut], P2.loc[:cut], atol=1e-8)
