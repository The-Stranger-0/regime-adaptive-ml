"""Next-week direction models, evaluated by purged walk-forward.

Label y[t] = 1 if NIFTY's close at t+5 trading days is above its close at t, else 0 (5 days = 1 week).
Baseline  : L2-regularised logistic regression (linear, few parameters, hard to overfit).
Stronger  : shallow, heavily regularised gradient-boosted trees (LightGBM) - captures
            non-linearities / interactions (e.g. momentum matters only when volatility is low).
Both are refit every `step` rows on an expanding window; features are standardised with
TRAINING-window mean/std only.
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
import lightgbm as lgb
from .cv import purged_walk_forward

H = 5


class Logit:
    """Logistic regression: P(up) = sigmoid(b + x.w), minimising log-loss + ||w||^2 / (2C)."""
    def __init__(self, C=0.1): self.C = C
    def fit(self, X, y):
        n, d = X.shape
        def f(p):
            z = X @ p[1:] + p[0]; pr = 1 / (1 + np.exp(-z))
            ll = -np.mean(y * np.log(pr + 1e-12) + (1 - y) * np.log(1 - pr + 1e-12)) + (p[1:] @ p[1:]) / (2 * self.C * n)
            g = np.r_[np.mean(pr - y), X.T @ (pr - y) / n + p[1:] / (self.C * n)]
            return ll, g
        self.p = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B").x; return self
    def predict_proba(self, X): return 1 / (1 + np.exp(-(X @ self.p[1:] + self.p[0])))


class GBM:
    """LightGBM native API (the sklearn wrapper is unavailable on this machine)."""
    def __init__(self, seed=0): self.seed = seed
    def fit(self, X, y):
        params = dict(objective="binary", learning_rate=0.03, max_depth=3, num_leaves=7, min_data_in_leaf=100,
                      bagging_fraction=0.7, bagging_freq=1, feature_fraction=0.7, lambda_l2=5.0,
                      seed=self.seed, verbose=-1, num_threads=1)
        self.m = lgb.train(params, lgb.Dataset(X, y), num_boost_round=150); return self
    def predict_proba(self, X): return self.m.predict(X)


def auc(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def walk_forward_predict(X: pd.DataFrame, y: pd.Series, make_model, min_train=756, step=21, embargo=5):
    """Return out-of-sample P(up) for every row from min_train on, plus the training base rate."""
    pred = pd.Series(np.nan, index=X.index); base = pd.Series(np.nan, index=X.index)
    for tr, te in purged_walk_forward(len(X), min_train, step, H, embargo):
        Xt = X.values[tr]; mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
        m = make_model().fit((Xt - mu) / sd, y.values[tr])
        pred.iloc[te] = m.predict_proba((X.values[te] - mu) / sd); base.iloc[te] = y.values[tr].mean()
    return pred, base
