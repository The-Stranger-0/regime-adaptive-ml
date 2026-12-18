import numpy as np
from src.stats import bootstrap_sharpe_diff, psr, expected_max_sharpe, stationary_indices

def test_bootstrap_null_covers_zero():
    rng = np.random.default_rng(0); x = rng.normal(4e-4, .01, 2500)
    r = bootstrap_sharpe_diff(x, x + rng.normal(0, 1e-3, 2500), block=10, n_boot=400)
    assert r["ci_lo"] < 0 < r["ci_hi"]

def test_bootstrap_detects_real_difference():
    rng = np.random.default_rng(1); a = rng.normal(1.5e-3, .01, 3000); b = rng.normal(0, .01, 3000)
    assert bootstrap_sharpe_diff(a, b, rf=0, n_boot=400)["ci_lo"] > 0

def test_psr_monotone_and_dsr_penalty():
    rng = np.random.default_rng(2); x = rng.normal(5e-4, .01, 2000)
    assert psr(x, 0) > psr(x, 3e-2)
    assert expected_max_sharpe(1e-5, 50) > expected_max_sharpe(1e-5, 5) > 0

def test_stationary_block_mean_length():
    rng = np.random.default_rng(3); ix = stationary_indices(20000, 20, rng)
    breaks = (np.diff(ix) != 1) & (np.diff(ix) != -(20000 - 1))
    assert 12 < 20000 / (breaks.sum() + 1) < 32
