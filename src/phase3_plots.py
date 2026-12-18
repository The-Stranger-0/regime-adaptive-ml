import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
R = pd.read_csv("data/trial_returns_base.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for n, st in [("buy_hold", "k"), ("ma200", "tab:orange"), ("voltarget_12", "tab:green"), ("regime2_soft", "tab:blue"), ("regime3_soft", "tab:cyan"), ("LEAKY_fullsample_soft", "tab:red")]:
    eq = (1 + R[n]).cumprod(); ax[0].semilogy(eq, c=st, lw=1.1, ls="--" if "LEAKY" in n else "-", label=n)
    ax[1].plot(eq / eq.cummax() - 1, c=st, lw=.8, ls="--" if "LEAKY" in n else "-")
ax[0].legend(); ax[0].set_title("Equity curves net of 'base' costs (start = 1, log scale); dashed red = leaky, not tradable")
ax[1].set_title("Drawdowns"); plt.tight_layout(); plt.savefig("figures/03_equity_curves.png", dpi=110)
