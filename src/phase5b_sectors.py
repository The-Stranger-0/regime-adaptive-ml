import numpy as np, pandas as pd, yfinance as yf, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from src.backtest import metrics
from src.costs import SCENARIOS
from src.stats import bootstrap_sharpe_diff, psr, sharpe
RF, TD = 0.05, 252
SEC = {"IT": "^CNXIT", "Bank": "^NSEBANK", "Auto": "^CNXAUTO", "FMCG": "^CNXFMCG", "Pharma": "^CNXPHARMA",
       "Metal": "^CNXMETAL", "Energy": "^CNXENERGY", "Realty": "^CNXREALTY", "Infra": "^CNXINFRA"}
DEF = ["FMCG", "Pharma"]
cache = Path("data/raw/sectors.csv")
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/raw/prices.csv", index_col=0, parse_dates=True)["nifty"].reindex(f.index)
if cache.exists(): S = pd.read_csv(cache, index_col=0, parse_dates=True)
else:
    S = pd.DataFrame({k: yf.download(v, start="2010-07-01", progress=False, auto_adjust=False)["Close"].squeeze() for k, v in SEC.items()})
    S.index = pd.to_datetime(S.index).tz_localize(None).normalize(); S.to_csv(cache)
S = S.reindex(f.index).dropna()                                   # common history for all 9 (starts 2011-07-12)
assert S.index.min() <= pd.Timestamp("2011-07-15")
px = px.reindex(S.index); rv = f["rv_21"].reindex(S.index)
P = pd.read_csv("data/regime_wf_k2.csv", index_col=0, parse_dates=True)["p1"].reindex(S.index)
rn = S.shift(-1) / S - 1                                          # next-day return of each sector (earned by weights set at t)
rn_n = px.shift(-1) / px - 1
EVAL = pd.Timestamp("2013-07-01"); REB = 5

def weekly(Wt):
    """Hold the weights fixed between rebalances every REB rows (cuts turnover)."""
    out = Wt.copy().astype(float); idx = np.arange(len(Wt))
    for i in idx:
        if i % REB: out.iloc[i] = out.iloc[i - 1]
    return out

ew = pd.DataFrame(1 / len(S.columns), index=S.index, columns=S.columns)
W = {"EW9_sectors": weekly(ew)}
cyc = [c for c in S.columns if c not in DEF]
tgt = pd.DataFrame(0.0, index=S.index, columns=S.columns)
for c in cyc: tgt[c] = (1 - P) / len(cyc)
for c in DEF: tgt[c] = P / len(DEF)
W["regime_prior"] = weekly(tgt.where(P.notna(), ew))              # defensives get weight P(stress): fixed ex-ante, no fitting
# fitted: expanding conditional mean of (sector - EW9) next-day return in each hard regime, hold top 3
hard = (P > .5).astype(int).where(P.notna()); ex_r = rn.sub(rn.mean(1), axis=0)
fit = pd.DataFrame(1 / len(S.columns), index=S.index, columns=S.columns)
for i in range(len(S) - 1):
    t = S.index[i]
    if np.isnan(hard.iloc[i]): continue
    m = (hard.iloc[:i] == hard.iloc[i]) & ex_r.iloc[:i].notna().all(axis=1)    # past days with the same regime label, outcome (next-day ret) already realised
    if m.sum() < 150: continue
    top = ex_r.iloc[:i][m.values].mean().nlargest(3).index
    fit.iloc[i] = 0.0; fit.loc[t, top] = 1 / 3
W["regime_fitted_top3"] = weekly(fit)
mom = S.pct_change(126); topm = mom.rank(axis=1, ascending=False) <= 3
W["momentum126_top3_noregime"] = weekly(topm.astype(float).div(topm.sum(1).replace(0, np.nan), axis=0).fillna(1 / len(S.columns)))

def run(Wt, cost):
    Wt = Wt.shift(0)                                                # weights decided at close t
    gross = (Wt * rn).sum(1) + (1 - Wt.sum(1)) * RF / TD
    turn = Wt.diff().abs().sum(1).fillna(Wt.abs().sum(1))
    net = gross - turn * cost.bps(rv) / 1e4
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turn}).iloc[:-1]

res, rets = {}, {}
bh = pd.DataFrame({"gross": rn_n + 0, "net": rn_n + 0, "turnover": 0.0}).iloc[:-1]
cost = SCENARIOS["base"]
for nm, Wt in W.items():
    for cn in ("zero", "base", "stress"):
        o = run(Wt, SCENARIOS[cn]).loc[EVAL:]
        m = metrics(o["net"], turnover=o["turnover"], rf=RF)
        res[(nm, cn)] = m
        if cn == "base": rets[nm] = o["net"]
b = bh.loc[EVAL:]; res[("NIFTY_buy_hold", "base")] = metrics(b["net"], turnover=b["turnover"], rf=RF); rets["NIFTY_buy_hold"] = b["net"]
tab = pd.DataFrame(res).T; pd.set_option("display.width", 250)
print(f"SECTOR ROTATION, eval {EVAL.date()} .. {S.index[-2].date()}, {len(b)} days, rebalance every {REB} days; fractional-weight returns on index series (no dividends)")
print(tab[["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Turnover/yr"]].round(3).to_string())
R = pd.DataFrame(rets); R.to_csv("data/sector_returns_base.csv"); tab.to_csv("data/phase5b_sectors.csv")
print("\nBootstrap of net Sharpe difference (block 20, 5000 draws)")
for a, bn in [("regime_prior", "EW9_sectors"), ("regime_fitted_top3", "EW9_sectors"), ("momentum126_top3_noregime", "EW9_sectors"),
              ("regime_fitted_top3", "momentum126_top3_noregime"), ("regime_prior", "NIFTY_buy_hold"), ("EW9_sectors", "NIFTY_buy_hold")]:
    r = bootstrap_sharpe_diff(R[a], R[bn], RF, 20, 5000); print(f"  {a:28s} minus {bn:26s} diff {r['diff']:+.3f}  95% CI [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")
print("\nregime_prior: avg weight on defensives", round(tgt[DEF].sum(1).loc[EVAL:].mean(), 3))
fw = W["regime_fitted_top3"].loc[EVAL:]; print("regime_fitted: share of days holding each sector\n", (fw > 0).mean().round(2).to_string())
plt.figure(figsize=(10, 5))
for n in R.columns: plt.semilogy((1 + R[n]).cumprod(), label=n, lw=1.1)
plt.legend(fontsize=8); plt.title("Sector rotation, net of base costs"); plt.tight_layout(); plt.savefig("figures/05b_sectors.png", dpi=110)
