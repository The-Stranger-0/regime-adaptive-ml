import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.backtest import metrics
from src.stats import bootstrap_sharpe_diff, psr, dsr, sharpe
RF = 0.05; TD = 252
R = pd.read_csv("data/trial_returns_base.csv", index_col=0, parse_dates=True)
ml_start = pd.Timestamp("2011-12-08")
key = ["buy_hold", "ma200", "voltarget_12", "regime2_soft", "regime3_soft", "regime2_vol12"]
pd.set_option("display.width", 250)

# ---- 1. sub-periods (net, base costs) ----
periods = {"2008-11..2009 (GFC rebound)": ("2008-11-03", "2009-12-31"), "2020 (COVID)": ("2020-01-01", "2020-12-31"),
           "2022": ("2022-01-01", "2022-12-31"), "2023-24 rally": ("2023-01-01", "2024-12-31"), "ALL": ("2008-11-03", "2026-12-31")}
rows = []
for pn, (a, b) in periods.items():
    for s in key:
        x = R[s].loc[a:b]; m = metrics(x, rf=RF); m["Return"] = (1 + x).prod() - 1
        rows.append({"period": pn, "strategy": s, **{k: m[k] for k in ("Return", "Vol", "Sharpe", "MaxDD")}})
sub = pd.DataFrame(rows); sub.to_csv("data/phase4_subperiods.csv", index=False)
print("SUB-PERIODS (net of base costs)")
for pn in periods: print(f"\n{pn}\n", sub[sub.period == pn].set_index("strategy")[["Return", "Vol", "Sharpe", "MaxDD"]].round(3).to_string())

# ---- 2. block-bootstrap Sharpe differences vs buy-and-hold ----
print("\nBOOTSTRAP: net Sharpe difference vs buy&hold (full window), 5000 stationary-bootstrap draws")
bb = []
for s in key[1:]:
    for blk in (10, 20, 60):
        r = bootstrap_sharpe_diff(R[s], R["buy_hold"], RF, blk, 5000); bb.append({"strategy": s, "block": blk, **r})
bb = pd.DataFrame(bb); bb.to_csv("data/phase4_bootstrap.csv", index=False)
print(bb.round(3).to_string(index=False))

# ---- 3. PSR and DSR ----
cand = [c for c in R.columns if not c.startswith(("ML_", "LEAKY"))]       # the 14 full-window tradable variants
ex = (R[cand] - RF / TD)
trial_sr = (ex.mean() / ex.std()).values                                   # daily-unit Sharpe of each trial
print("\nPSR / DSR (full window; trial Sharpe dispersion from the 14 full-window variants)")
out = []
for s in key:
    e = ex[s].values
    row = {"strategy": s, "SR_ann": sharpe(e), "PSR(SR>0)": psr(e, 0)}
    for N in (14, 20, 50):
        p, sr0 = dsr(e, trial_sr, N); row[f"DSR_N{N}"] = p
    out.append(row)
dd = pd.DataFrame(out).set_index("strategy"); print(dd.round(3).to_string())
print(f"expected best-of-noise Sharpe (annualised): N=14 {dsr(ex['buy_hold'].values, trial_sr, 14)[1]:.3f}, N=50 {dsr(ex['buy_hold'].values, trial_sr, 50)[1]:.3f}")
dd.to_csv("data/phase4_psr_dsr.csv")
# leakage effect
for a, b in [("regime2_soft", "LEAKY_fullsample_soft"), ("regime2_hard", "LEAKY_fullsample_hard")]:
    print(f"look-ahead fix: {b} Sharpe {sharpe(R[b].values-RF/TD):.3f} -> {a} {sharpe(R[a].values-RF/TD):.3f}; "
          f"maxDD {metrics(R[b],rf=RF)['MaxDD']:.3f} -> {metrics(R[a],rf=RF)['MaxDD']:.3f}")
r = bootstrap_sharpe_diff(R["LEAKY_fullsample_soft"], R["regime2_soft"], RF, 20, 5000); print("   leaky minus honest Sharpe diff, 95% CI:", {k: round(v, 3) for k, v in r.items()})

# ---- 4. figures ----
fig, ax = plt.subplots(1, 4, figsize=(14, 3.8), sharey=False)
for a_, pn in zip(ax, list(periods)[:4]):
    d = sub[sub.period == pn].set_index("strategy").loc[key]
    a_.bar(range(len(key)), d["Return"] * 100, color=["k", "tab:orange", "tab:green", "tab:blue", "tab:cyan", "tab:purple"])
    a_.set_xticks(range(len(key))); a_.set_xticklabels(key, rotation=75, fontsize=7); a_.set_title(pn, fontsize=9); a_.axhline(0, c="grey", lw=.5)
ax[0].set_ylabel("period return, %, net of base costs"); plt.tight_layout(); plt.savefig("figures/04_subperiods.png", dpi=110)
fig, ax = plt.subplots(figsize=(8, 4))
b = bb[bb.block == 20].set_index("strategy")
ax.errorbar(range(len(b)), b["diff"], yerr=[b["diff"] - b["ci_lo"], b["ci_hi"] - b["diff"]], fmt="o", capsize=4)
ax.axhline(0, c="k", lw=.8); ax.set_xticks(range(len(b))); ax.set_xticklabels(b.index, rotation=30); ax.set_title("Net Sharpe minus buy&hold Sharpe, 95% block-bootstrap CI (block=20)")
plt.tight_layout(); plt.savefig("figures/04_bootstrap.png", dpi=110)
