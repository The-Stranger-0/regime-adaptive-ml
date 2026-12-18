# Regime-adaptive ML on NIFTY 50: one-page write-up

**Question.** Do market regimes, estimated using only information available at the time, improve a NIFTY 50 strategy or risk forecast after costs?

**Method.** Daily data 2007-2026 (NIFTY, India VIX, USD/INR, S&P 500, US 10y). A 2- or 3-state Gaussian Hidden Markov Model (HMM) on daily return and log 21-day realised volatility is refit every month-end on all data so far (219 refits, first out-of-sample day 2008-11-03). Only *filtered* probabilities (past data only) are used; states are relabelled by volatility each refit. Strategies: exposure = 1 - P(stress), a hard version, regime x volatility-target; baselines: buy-and-hold, 200-day MA, volatility target. Costs: fixed bps + slippage scaled by volatility, five scenarios, one-day execution delay, break-even cost. ML: logistic regression and LightGBM on next-week direction, purged walk-forward (5-day purge + 5-day embargo), with and without regime features. Significance: stationary block bootstrap of the net Sharpe difference vs buy-and-hold; probabilistic/deflated Sharpe. Extension: regime-mixture 1-day VaR vs four alternatives (Kupiec, Christoffersen, Diebold-Mariano) and regime-based sector rotation.

**Findings.**
1. *No strategy beat buy-and-hold on net Sharpe* (0.48): MA 0.25, vol-target 0.37, regime 2-state 0.29, regime 3-state 0.39. Break-even cost is 0 bps (they lose even gross). Differences vs buy-and-hold are not significant (all 95% bootstrap CIs include 0).
2. *Risk reduction is real:* max drawdown -38% (buy-and-hold) vs -20% (vol target) and -28% (3-state regime). The regimes helped in 2020 (Sharpe 0.82 vs 0.45) but cost return in the 2023-24 rally.
3. *Look-ahead inflates results:* full-sample smoothed regimes gave Sharpe 0.44 / max DD -21% vs honest 0.30 / -29% (2-state). The gap is large but its CI [-0.19, +0.46] includes 0, and it is not uniform: for 3 states the leaky version was *not* better.
4. *Filtered regimes lag:* the honest stress state switches on after drawdowns begin and flags 14% of days vs 34% for the full-sample version. Early refits (2009-10) are unstable, and parameters drift as history grows.
5. *ML has no edge:* out-of-sample AUC ~0.50 for weekly direction; regime features add nothing.
6. *Regimes for risk:* the 2-state mixture 99% VaR passes Kupiec and independence tests (1.13% breaches) and is evenly calibrated across calm/stress days (1.15%/1.0%) where historical simulation is not (0.8%/2.3%). It beats historical simulation on quantile loss but not clearly GARCH/EWMA/VIX-implied, is slightly conservative at 95%, and being a two-level step it cannot scale up at the peak of a crash.
7. *Sector rotation:* no value added over equal-weight, whether the sector split is prespecified or learned.

**What didn't work / mistakes made.**
* My first ML run showed Sharpe above 2 and AUC 0.67. The cause was my own bug: the saved features file also contained the next-day return label and the feature list picked it up. Single-feature AUCs exposed it (label alone: 0.695, every real feature: <=0.52). Fixed with a feature whitelist plus a test; all ML numbers are from the corrected run.
* Library constraints (blocked compiled modules) forced a from-scratch HMM; verified by causality tests rather than against a reference implementation (an independent check against hmmlearn on another machine would be worthwhile).
* The regime-conditional rules lost to simple vol targeting: realised volatility already carries most of the information, and stress days were followed by *higher* mean next-day returns (rebounds), so de-risking cost return.
* Fitting sector choices per regime from past data was worse than doing nothing: sector leadership did not persist.

**Caveats.** One market, one sample dominated by a long bull run and a few crises; 2008 only partly covered; Yahoo price indices; assumed costs and 5% cash rate; the vol-target level (12%), no-trade band (10%), state count and minimum history were my choices; ~20 strategy variants and ~40 VaR tests were run, so isolated significant results should be discounted. A null result honestly reported is the main conclusion: regimes are a better risk-monitoring tool than a return-timing tool.
