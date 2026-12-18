import json, numpy as np, pandas as pd
from src import strategies as S
from src.backtest import run, metrics, breakeven_bps
from src.costs import SCENARIOS, CostModel
from src.ml import walk_forward_predict, Logit, GBM, auc, H

RF = 0.05
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/raw/prices.csv", index_col=0, parse_dates=True)["nifty"].reindex(f.index)
P2 = pd.read_csv("data/regime_wf_k2.csv", index_col=0, parse_dates=True)["p1"]
P3 = pd.read_csv("data/regime_wf_k3.csv", index_col=0, parse_dates=True)["p2"]
Fs = pd.read_csv("data/regime_full_k2.csv", index_col=0, parse_dates=True)["p1"]
start = P2.first_valid_index(); rv = f["rv_21"]
W = {}                                                    # all candidate weight series = the TRIAL REGISTER
W["buy_hold"] = S.buy_hold(f.index); W["ma200"] = S.ma200(f)
for t in (0.08, 0.10, 0.12, 0.15, 0.20):
    W[f"voltarget_{int(t*100)}"] = S.band(S.vol_target(f, t))
W["voltarget_12_noband"] = S.vol_target(f, .12)
W["regime2_soft"] = S.band(S.regime_soft(P2)); W["regime2_soft_noband"] = S.regime_soft(P2)
W["regime2_hard"] = S.regime_hard(P2); W["regime2_vol12"] = S.band(S.regime_vol(f, P2, .12))
W["regime3_soft"] = S.band(S.regime_soft(P3)); W["regime3_hard"] = S.regime_hard(P3)
W["LEAKY_fullsample_soft"] = S.band(S.regime_soft(Fs)); W["LEAKY_fullsample_hard"] = S.regime_hard(Fs)

# ---- ML: next-week direction ----
from src.features import FEATURE_COLUMNS
cols = list(FEATURE_COLUMNS)
assert not any("fwd" in c or "label" in c for c in cols), "label column leaked into features"
y = ((px.shift(-H) / px) > 1).astype(float).where(px.shift(-H).notna())
D = f[cols].join(P2.rename("p_stress")).loc[start:].dropna()
y = y.reindex(D.index); ok = y.notna()
ml = {}
for nm, mk in [("logit", Logit), ("gbm", GBM)]:
    for reg in (False, True):
        X = D if reg else D.drop(columns="p_stress")
        # rows without a resolved label (last H days) never enter training; they are only predicted
        Xl = X.copy(); yy = y.fillna(0)
        pred, base = walk_forward_predict(Xl, yy, mk)
        ml[f"{nm}_{'reg' if reg else 'noreg'}"] = (pred, base)
mlrows = []
for k, (pred, base) in ml.items():
    sel = pred.notna() & ok
    acc = ((pred[sel] > .5) == (y[sel] == 1)).mean(); acc_base = ((base[sel] > .5) == (y[sel] == 1)).mean()
    mlrows.append({"model": k, "n": int(sel.sum()), "AUC": auc(y[sel].values, pred[sel].values), "Acc": acc,
                   "Acc_always_majority": acc_base, "uptime_rate": y[sel].mean()})
    sig = (pred > base).astype(float).where(pred.notna())                  # long if P(up) beats the training base rate
    wk = sig.copy(); wk.iloc[:] = np.nan
    vals = sig.dropna(); idx = vals.index[::H]                              # rebalance once per week (every 5 rows)
    wk.loc[idx] = vals.loc[idx]; W[f"ML_{k}"] = wk.ffill().reindex(f.index)
ml_tab = pd.DataFrame(mlrows).set_index("model"); print("\nML out-of-sample predictive quality\n", ml_tab.round(4).to_string())
ml_start = ml["logit_reg"][0].first_valid_index()

def table(names, cost, a, delay=0):
    rows, rets = {}, {}
    for n in names:
        o = run(W[n], px, rv, cost, delay, RF).loc[a:]
        rows[n] = metrics(o["net"], o["w"], o["turnover"], RF); rets[n] = o["net"]
    return pd.DataFrame(rows).T, pd.DataFrame(rets)

main = ["buy_hold", "ma200", "voltarget_12", "regime2_soft", "regime2_hard", "regime2_vol12", "regime3_soft", "regime3_hard",
        "LEAKY_fullsample_soft", "LEAKY_fullsample_hard"]
pd.set_option("display.width", 250)
for label, a, names in [("FULL WINDOW from " + str(start.date()), start, main),
                        ("ML WINDOW from " + str(ml_start.date()), ml_start, ["buy_hold", "ma200", "voltarget_12", "regime2_soft"] + [k for k in W if k.startswith("ML_")])]:
    for cn in ("zero", "base"):
        t, _ = table(names, SCENARIOS[cn], a); print(f"\n=== {label} | costs: {cn} | rf={RF:.0%} ===\n", t.round(3).to_string())
# robustness: cost scenarios and execution delay for the key strategies, net Sharpe
key = ["buy_hold", "ma200", "voltarget_12", "regime2_soft", "regime2_hard", "regime2_vol12"]
sens = {}
for cn in SCENARIOS:
    for d in (0, 1):
        t, _ = table(key, SCENARIOS[cn], start, d); sens[f"{cn}|delay{d}"] = t["Sharpe"]
print("\nNET SHARPE by cost scenario and execution delay (full window)\n", pd.DataFrame(sens).round(3).to_string())
print("\nSENSITIVITY: vol-target level and band (net Sharpe, base costs)")
print(table([f"voltarget_{x}" for x in (8, 10, 12, 15, 20)] + ["voltarget_12_noband", "regime2_soft", "regime2_soft_noband"], SCENARIOS["base"], start)[0][["Sharpe", "MaxDD", "Turnover/yr"]].round(3).to_string())
bh_net = run(W["buy_hold"], px, rv, SCENARIOS["base"], 0, RF).loc[start:]["net"]
print("\nBREAK-EVEN flat one-way cost (bps) at which net Sharpe == buy&hold's:")
for n in ["ma200", "voltarget_12", "regime2_soft", "regime2_hard", "regime2_vol12"]:
    print(f"  {n:16s} {breakeven_bps(W[n].loc[start:], px.loc[start:], rv.loc[start:], bh_net, 0, RF):7.1f}")
# save for Phase 4: every trial's net return (base costs) -> multiple-testing correction later
_, R = table(list(W), SCENARIOS["base"], start); R.to_csv("data/trial_returns_base.csv")
pd.DataFrame(W).to_csv("data/weights.csv"); ml_tab.to_csv("data/ml_quality.csv")
print("\ntrials registered:", len(W), list(W))
