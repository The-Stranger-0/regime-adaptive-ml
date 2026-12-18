import nbformat as nbf
M = nbf.v4.new_markdown_cell; C = nbf.v4.new_code_cell
SETUP = C("import sys, os; os.chdir(os.path.abspath('..')); sys.path.insert(0, '.')\nimport pandas as pd, numpy as np\nfrom IPython.display import Image, display\npd.set_option('display.width', 200)")
def save(name, cells):
    nb = nbf.v4.new_notebook(); nb.cells = [SETUP] + cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, f"notebooks/{name}.ipynb")

save("01_data_and_features", [
 M("# Phase 1 - Data and features\n\nDaily NIFTY 50 (`^NSEI`), India VIX, USD/INR, S&P 500 and US 10-year yield from Yahoo Finance.\n\n**Timing rule.** A row dated *t* may only contain information known at the NSE close (15:30 IST) on day *t*. NIFTY and India VIX are both computed by NSE in that session. USD/INR, the S&P 500 and the US yield close *after* the Indian session, so they are lagged one day. Every feature is a backward-looking window (realised volatility = standard deviation of daily log returns x sqrt(252); momentum = cumulative log return; drawdown = distance below the running peak)."),
 C("from src.data import load_aligned\nfrom src.features import build_features, FEATURE_COLUMNS\ndf = load_aligned(); f = build_features(df)\nprint(df.index.min().date(), df.index.max().date(), len(df), 'days')\nf.describe().T[['count','mean','std','min','max']].round(3)"),
 C("display(Image('figures/01_data_overview.png'))"),
 M("**The no-look-ahead test** (`tests/test_no_lookahead.py`): recompute all features on data truncated at date *t* and on data where everything after *t* is scrambled; rows up to *t* must be identical. A second test confirms the check actually catches a deliberately leaky feature, and a third checks that no label column is on the feature whitelist (this caught a real bug in Phase 3: see the write-up)."),
 C("import subprocess; print(subprocess.run([sys.executable,'-m','pytest','tests/test_no_lookahead.py','-q'],capture_output=True,text=True).stdout[-300:])")])

save("02_regime_detection", [
 M("# Phase 2 - Regime detection, done honestly\n\nA **Hidden Markov Model (HMM)** assumes the market is in one hidden state each day (e.g. calm or stressed). Each state has its own mean and variance of returns; the state moves with fixed transition probabilities. We fit it ourselves by Expectation-Maximisation (`src/hmm.py`) because the usual library is blocked on this machine.\n\n* **Filtered** probability P(state at t | data up to t) - tradable.\n* **Smoothed** probability P(state at t | all data) - uses the future, not tradable. The original project's full-sample fit is this kind of look-ahead.\n\nWalk-forward: refit every month-end on all data to date (219 refits from 2008-10), freeze parameters, run the forward pass over the next month. States are relabelled each fit by ascending volatility to handle label switching."),
 C("display(Image('figures/02_regimes_k2.png'))"),
 M("Blue = honest (filtered, walk-forward). Red = cheating (full-sample smoothed). The cheating version marks whole turbulent stretches cleanly (34% of days stressed); the honest one lights up late and flags only 14%."),
 C("display(Image('figures/02_stability_k2.png'))"),
 M("**Stability.** Once enough history exists, consecutive refits agree on ~99% of the last 252 days. Early fits (2009-10) are unstable (agreement down to 75%), and the parameters drift: the calm state's annualised volatility falls from ~27% to ~12% as history accumulates. A regime is *relative to the sample seen so far*."),
 C("L = pd.read_csv('data/hmm_log_k2.csv', index_col=0, parse_dates=True); L[['n_train','vol_0','vol_1','stay_0','stay_1','agree_prev']].iloc[::30].round(3)")])

save("03_strategy_and_costs", [
 M("# Phase 3 - Strategies, costs and ML\n\nTiming: weight w[t] is set at the close of day t and earns the return from t to t+1. Cash earns an assumed 5% a year.\n\n**Cost model** (`src/costs.py`): one-way cost in basis points = fixed (brokerage, taxes, quoted half-spread) + slippage x (realised volatility / 15%). Slippage scales with volatility because spreads widen and impact rises in stress, exactly when regime strategies trade. Scenarios: zero, flat 5, flat 10, base (5+5), stress (8+12). Also: one-day execution delay, a no-trade band, break-even cost. **These rates are assumptions, not measured fills.**"),
 C("print(open('results/tables.md').read().split('### Bootstrap')[0])"),
 C("display(Image('figures/03_equity_curves.png'))"),
 M("**ML** (logistic regression baseline, LightGBM stronger model; next-week direction; purged walk-forward with a 5-day purge + 5-day embargo). Out-of-sample AUC is ~0.50 with or without regime features - weekly direction is not predictable from these inputs. (A first run showed AUC 0.67 because my code let the next-day return label into the features; the whitelist and test now prevent that.)"),
 C("pd.read_csv('data/ml_quality.csv', index_col=0).round(4)")])

save("04_evaluation", [
 M("# Phase 4 - Evaluation\n\nSub-periods, block-bootstrap significance of the Sharpe difference vs buy-and-hold (stationary bootstrap resamples *blocks* of days to preserve volatility clustering, same dates for both strategies), and the Probabilistic / Deflated Sharpe Ratio (PSR/DSR: the probability the true Sharpe beats zero / beats the best you would expect from the number of variants tried)."),
 C("s = pd.read_csv('data/phase4_subperiods.csv'); s.pivot(index='strategy', columns='period', values='Sharpe').round(2)"),
 C("display(Image('figures/04_subperiods.png'))"),
 C("b = pd.read_csv('data/phase4_bootstrap.csv'); b[b.block==20].round(3)"),
 C("display(Image('figures/04_bootstrap.png'))"),
 C("pd.read_csv('data/phase4_psr_dsr.csv').round(3)"),
 M("All bootstrap intervals include zero: with ~18 years of daily data we cannot distinguish any of these strategies from buy-and-hold. DSR values (0.58-0.87 for regime variants vs 0.91-0.93 for buy-and-hold) show no evidence of skill beyond noise.")])

save("05_var_and_sectors", [
 M("# Phase 5 - Regimes for risk (VaR) and for sector rotation\n\n**VaR** at 99% = the loss exceeded on 1% of days. A model is calibrated if breaches occur ~1% of the time (Kupiec test) and are not clustered (Christoffersen independence test). Regime VaR = mixture of the state return distributions weighted by tomorrow's predicted state probabilities."),
 C("pd.read_csv('data/phase5a_var_99.csv', index_col=0).astype(float).round(4)"),
 C("pd.read_csv('data/phase5a_var_95.csv', index_col=0).astype(float).round(4)"),
 C("display(Image('figures/05a_var.png'))"),
 M("The 2-state regime VaR passes both tests at 99% and breaches at an even ~1.0% in stress and ~1.15% in calm days; historical simulation breaches 2.3% in stress vs 0.8% in calm. It beats historical simulation on pinball loss (Diebold-Mariano p=0.02) but is not clearly better than GARCH/EWMA/VIX-implied, and at 95% it is slightly too conservative."),
 C("sec = pd.read_csv('data/phase5b_sectors.csv', index_col=[0,1]); sec.xs('base', level=1)[['CAGR','Vol','Sharpe','MaxDD','Turnover/yr']].round(3)"),
 C("display(Image('figures/05b_sectors.png'))"),
 M("Sector rotation: the pre-specified rule (defensives FMCG+Pharma get weight P(stress)) is indistinguishable from equal-weight; letting data pick each regime's best sectors did worse; the no-regime momentum control did not beat equal-weight either.")])
