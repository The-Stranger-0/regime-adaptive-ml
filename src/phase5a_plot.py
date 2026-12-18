import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
F = pd.read_pickle("data/var_forecasts.pkl")
nxt = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)["fwd_ret_1d"]; start = pd.Timestamp("2008-11-03")
fig, ax = plt.subplots(2, 1, figsize=(12, 9))
w = slice("2019-10-01", "2020-12-31")
ax[0].plot(nxt.loc[w], c="grey", lw=.6, label="next-day return")
for n, c in [("hist_sim_500d", "tab:orange"), ("EWMA_normal", "tab:green"), ("regime_mixture_k2", "tab:blue")]:
    ax[0].plot(-F[(n, .99)].loc[w], c=c, lw=1.4, label=f"-VaR99 {n}")
ax[0].legend(fontsize=8); ax[0].set_title("99% VaR around the COVID crash (2019-10 to 2020-12): which models adapt in time?")
for n, c in [("hist_sim_500d", "tab:orange"), ("EWMA_normal", "tab:green"), ("regime_mixture_k2", "tab:blue"), ("GARCH11_t", "tab:red")]:
    ax[1].plot((nxt < -F[(n, .99)]).astype(int).loc[start:].cumsum(), c=c, label=n)
ax[1].plot(pd.Series(np.arange(len(nxt.loc[start:])) * .01, index=nxt.loc[start:].index), c="k", ls="--", label="expected (1%)")
ax[1].legend(fontsize=8); ax[1].set_title("Cumulative 99% VaR breaches, 2008-11 to 2026-12"); plt.tight_layout(); plt.savefig("figures/05a_var.png", dpi=110)
