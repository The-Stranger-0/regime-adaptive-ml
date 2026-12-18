import numpy as np, pandas as pd
from src.ml import walk_forward_predict, Logit, auc, H
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/raw/prices.csv", index_col=0, parse_dates=True)["nifty"].reindex(f.index)
y = ((px.shift(-H) / px) > 1).astype(float)
D = f.loc["2008-11-03":].dropna(); yy = y.reindex(D.index)
groups = {"price_only": ["ret_1d","rv_5","rv_21","rv_63","mom_21","mom_63","mom_126","mom_252","drawdown","dist_ma200","range_21"],
          "vix_only": ["vix","vix_chg_5","vix_rel"], "xasset_only": ["usdinr_mom_21","spx_mom_21","us10y_chg_21"]}
for g, c in groups.items():
    p, _ = walk_forward_predict(D[c], yy.fillna(0), Logit)
    s = p.notna() & yy.notna(); print(f"{g:12s} AUC {auc(yy[s].values, p[s].values):.4f}")
for c in D.columns:
    p, _ = walk_forward_predict(D[[c]], yy.fillna(0), Logit)
    s = p.notna() & yy.notna(); print(f"  single {c:15s} AUC {auc(yy[s].values, p[s].values):.4f}")
