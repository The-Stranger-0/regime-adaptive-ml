"""Minimal Gaussian Hidden Markov Model fitted by EM (Baum-Welch), written in numpy.

Parameters: startprob (pi), transmat (A), per-state mean mu_i and full covariance S_i.
EM loop:  E-step = forward-backward gives P(state_t=i | all data) and P(state_t=i, state_{t+1}=j | all data);
          M-step = re-estimate pi, A, mu, S as weighted averages using those probabilities.
Each iteration cannot lower the likelihood; we stop when the gain is tiny.
"""
import numpy as np
from numba import njit

MIN_COV = 1e-3   # ridge on covariances so a state cannot collapse onto a single point


@njit(cache=True)
def _fb(logB, pi, A):
    """Scaled forward-backward (probability space, normalised each step to avoid underflow).
    Returns log-likelihood, smoothed gamma[t,i], and xi summed over t (expected transition counts)."""
    n, k = logB.shape
    off = np.empty(n)
    B = np.empty((n, k))
    for t in range(n):
        off[t] = logB[t].max()
        B[t] = np.exp(logB[t] - off[t])                # row-rescaled emissions (rescaling cancels when normalising)
    alpha, beta, c = np.zeros((n, k)), np.ones((n, k)), np.zeros(n)
    a = pi * B[0]; c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ A) * B[t]; c[t] = a.sum(); alpha[t] = a / c[t]
    for t in range(n - 2, -1, -1):
        b = A @ (B[t + 1] * beta[t + 1]); beta[t] = b / c[t + 1]
    gamma = alpha * beta
    for t in range(n):
        gamma[t] /= gamma[t].sum()
    xi = np.zeros((k, k))
    for t in range(n - 1):
        m = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A / c[t + 1]
        xi += m / m.sum()
    return np.log(c).sum() + off.sum(), gamma, xi


@njit(cache=True)
def _forward(logB, pi, A):
    """Filtered probabilities only: alpha_t(i) = P(state_t=i | x_1..x_t). Row t uses data up to t."""
    n, k = logB.shape
    out = np.zeros((n, k))
    for t in range(n):
        b = np.exp(logB[t] - logB[t].max())
        a = (pi if t == 0 else out[t - 1] @ A) * b
        out[t] = a / a.sum()
    return out


class GaussianHMM:
    def __init__(self, k, n_iter=200, tol=1e-4, random_state=0):
        self.k, self.n_iter, self.tol = k, n_iter, tol
        self.rng = np.random.default_rng(random_state)

    # log N(x_t | mu_i, S_i) for every t, i
    def _compute_log_likelihood(self, X):
        n, d = X.shape
        out = np.empty((n, self.k))
        for i in range(self.k):
            diff = X - self.means_[i]
            L = np.linalg.cholesky(self.covars_[i])
            z = np.linalg.solve(L, diff.T)
            out[:, i] = -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)
        return out

    def _forward_backward(self, logB):
        ll, gamma, xi_sum = _fb(logB, self.startprob_, self.transmat_)
        self._xi_sum = xi_sum
        return ll, gamma, xi_sum

    def _init(self, X, mode):
        n, d = X.shape
        if mode == 0:                      # deterministic: split days into k groups by volatility column
            q = np.argsort(np.argsort(X[:, -1])) * self.k // n
            resp = np.eye(self.k)[q]
        else:
            resp = self.rng.dirichlet(np.ones(self.k), n)
        self.startprob_ = np.full(self.k, 1 / self.k)
        self.transmat_ = np.full((self.k, self.k), 0.1 / max(self.k - 1, 1)) + np.eye(self.k) * (0.9 - 0.1 / max(self.k - 1, 1))
        self._mstep_emission(X, resp)

    def _mstep_emission(self, X, g):
        d = X.shape[1]
        w = g.sum(0) + 1e-10
        self.means_ = (g.T @ X) / w[:, None]
        self.covars_ = np.empty((self.k, d, d))
        for i in range(self.k):
            diff = X - self.means_[i]
            self.covars_[i] = (g[:, i, None] * diff).T @ diff / w[i] + MIN_COV * np.eye(d)

    def fit(self, X, init_mode=0):
        self._init(X, init_mode)
        prev = -np.inf
        for _ in range(self.n_iter):
            ll, g, xi = self._forward_backward(self._compute_log_likelihood(X))
            self.startprob_ = g[0] / g[0].sum()
            T = xi + 1e-10
            self.transmat_ = T / T.sum(1, keepdims=True)
            self._mstep_emission(X, g)
            if ll - prev < self.tol: break
            prev = ll
        return self

    def score(self, X):
        return self._forward_backward(self._compute_log_likelihood(X))[0]

    def filter(self, X):                   # FILTERED probabilities (past only)
        return _forward(self._compute_log_likelihood(X), self.startprob_, self.transmat_)

    def predict_proba(self, X):            # SMOOTHED probabilities (uses the whole sample, incl. future)
        return self._forward_backward(self._compute_log_likelihood(X))[1]
