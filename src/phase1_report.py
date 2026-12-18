import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from src.data import load_aligned
from src.features import build_features, forward_return

df = load_aligned(refresh=True)
f = build_features(df)
y = forward_return(df, 1)
print("rows", len(df), df.index.min().date(), df.index.max().date())
print("\nmissing share per raw column:\n", df.isna().mean().round(4))
print("\nfeatures first valid date:\n", f.apply(lambda s: s.first_valid_index()).dt.date.to_string())
print("\nlargest |daily return| days:\n", f["ret_1d"].abs().nlargest(6).round(4).to_string())
gaps = df.index.to_series().diff().dt.days
print("\nlargest calendar gaps (days):\n", gaps.nlargest(5).to_string())
ann = f["ret_1d"].mean()*252, f["ret_1d"].std()*np.sqrt(252)
print(f"\nbuy&hold log-ret ann mean {ann[0]:.3f}, ann vol {ann[1]:.3f}")
print("\nfeature summary:\n", f.describe().T[["count","mean","std","min","max"]].round(3).to_string())
f.assign(fwd_ret_1d=y).to_csv("data/features.csv")

fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].semilogy(df["nifty"], lw=1); ax[0].set_title("NIFTY 50 close (log scale)")
ax[1].plot(f["rv_21"], lw=.8, label="21-day realised vol"); ax[1].plot(f["vix"]/100, lw=.8, label="India VIX /100")
ax[1].legend(); ax[1].set_title("Realised vs implied volatility (annualised)")
ax[2].fill_between(f.index, f["drawdown"], 0, color="tab:red", alpha=.5); ax[2].set_title("Drawdown from running peak")
plt.tight_layout(); plt.savefig("figures/01_data_overview.png", dpi=110)
plt.figure(figsize=(9,7)); plt.imshow(f.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
plt.xticks(range(f.shape[1]), f.columns, rotation=90, fontsize=7); plt.yticks(range(f.shape[1]), f.columns, fontsize=7)
plt.colorbar(); plt.title("Feature correlations"); plt.tight_layout(); plt.savefig("figures/01_feature_corr.png", dpi=110)
