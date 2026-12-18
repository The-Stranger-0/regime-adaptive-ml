"""Regenerate every results table used in README / write-up from saved data (no hand-typed numbers)."""
import pandas as pd
from src.backtest import run, metrics
from src.costs import SCENARIOS
RF = 0.05
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/raw/prices.csv", index_col=0, parse_dates=True)["nifty"].reindex(f.index)
W = pd.read_csv("data/weights.csv", index_col=0, parse_dates=True); rv = f["rv_21"]
start = pd.Timestamp("2008-11-03")
names = ["buy_hold", "ma200", "voltarget_12", "regime2_soft", "regime2_hard", "regime3_soft", "regime3_hard", "regime2_vol12",
         "LEAKY_fullsample_soft"]
def tab(cost, cols):
    rows = {}
    for n in names:
        o = run(W[n], px, rv, SCENARIOS[cost], 0, RF).loc[start:]
        rows[n] = metrics(o["net"], o["w"], o["turnover"], RF)
    return pd.DataFrame(rows).T[cols]
cols = ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Turnover/yr", "HitRate"]
def md(df):
    d = df.copy()
    for c in d.columns:
        d[c] = d[c].map(lambda x: f"{x:.1%}" if c in ("CAGR", "Vol", "MaxDD", "HitRate") else f"{x:.2f}")
    return d.to_markdown() if hasattr(d, "to_markdown") else d.to_string()
try: import tabulate
except ImportError: pass
out = {}
for c in ("zero", "base", "stress"): out[c] = tab(c, cols); out[c].to_csv(f"results/main_{c}.csv")
sub = pd.read_csv("data/phase4_subperiods.csv"); boot = pd.read_csv("data/phase4_bootstrap.csv"); dsr = pd.read_csv("data/phase4_psr_dsr.csv")
v95 = pd.read_csv("data/phase5a_var_95.csv", index_col=0); v99 = pd.read_csv("data/phase5a_var_99.csv", index_col=0)
sec = pd.read_csv("data/phase5b_sectors.csv", index_col=[0, 1]); ml = pd.read_csv("data/ml_quality.csv", index_col=0)
with open("results/tables.md", "w") as fh:
    fh.write("### Gross (zero cost)\n\n" + md(out["zero"]) + "\n\n### Net, base costs\n\n" + md(out["base"]) +
             "\n\n### Net, stress costs\n\n" + md(out["stress"]) + "\n")
    fh.write("\n### Bootstrap (block 20)\n\n" + boot[boot.block == 20].round(3).to_markdown(index=False) + "\n")
    fh.write("\n### PSR / DSR\n\n" + dsr.round(3).to_markdown(index=False) + "\n")
    fh.write("\n### Sub-periods (net, base)\n\n" + sub.round(3).to_markdown(index=False) + "\n")
    fh.write("\n### ML out-of-sample\n\n" + ml.round(4).to_markdown() + "\n")
    fh.write("\n### VaR 95%\n\n" + v95.astype(float).round(4).to_markdown() + "\n\n### VaR 99%\n\n" + v99.astype(float).round(4).to_markdown() + "\n")
    fh.write("\n### Sectors\n\n" + sec[["CAGR", "Vol", "Sharpe", "MaxDD", "Turnover/yr"]].astype(float).round(3).to_markdown() + "\n")
print(open("results/tables.md").read()[:3500])
