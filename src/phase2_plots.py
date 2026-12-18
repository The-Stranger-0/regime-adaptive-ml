import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/raw/prices.csv", index_col=0, parse_dates=True)["nifty"].reindex(f.index)
ret = f["fwd_ret_1d"]                     # next-day log return: earned by a position set at today's close
def stats(x):
    x = x.dropna(); return x.mean()*252, x.std()*np.sqrt(252), x.mean()/x.std()*np.sqrt(252)

for k in (2, 3):
    W = pd.read_csv(f"data/regime_wf_k{k}.csv", index_col=0, parse_dates=True).dropna()
    S = pd.read_csv(f"data/regime_full_k{k}.csv", index_col=0, parse_dates=True).loc[W.index]
    pw, ps = W.iloc[:, -1], S.iloc[:, -1]            # probability of the most stressed state
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
    ax[0].semilogy(px.loc[W.index], c="k", lw=.8); ax[0].set_title(f"NIFTY 50 with walk-forward stressed-regime shading (k={k})")
    for a_, p_, lab, col in [(1, pw, "walk-forward filtered (honest)", "tab:blue"), (2, ps, "full-sample smoothed (cheating)", "tab:red")]:
        ax[a_].fill_between(p_.index, p_, 0, color=col, alpha=.6); ax[a_].set_ylim(0, 1)
        ax[a_].set_title(f"P(most stressed state) - {lab}")
    ax[0].fill_between(pw.index, 0, 1, where=pw > .5, color="tab:blue", alpha=.2, transform=ax[0].get_xaxis_transform())
    ax[0].fill_between(ps.index, 0, 1, where=ps > .5, color="tab:red", alpha=.2, transform=ax[0].get_xaxis_transform())
    plt.tight_layout(); plt.savefig(f"figures/02_regimes_k{k}.png", dpi=110); plt.close()

    # agreement and the leak, preview with NO costs: exposure = 1 - P(stress), earns next-day return
    hard_w, hard_s = pw > .5, ps > .5
    print(f"\n=== k={k} === OOS days {len(W)}  {W.index[0].date()} .. {W.index[-1].date()}")
    print(f"share of days in stress: walk-forward {hard_w.mean():.3f}, full-sample {hard_s.mean():.3f}; hard-label agreement {(hard_w==hard_s).mean():.3f}")
    print("regime switches per year: wf %.1f, full %.1f" % (hard_w.astype(int).diff().abs().sum()/(len(W)/252), hard_s.astype(int).diff().abs().sum()/(len(W)/252)))
    r = ret.loc[W.index]
    print("annualised mean/vol/Sharpe(log, gross, rf=0) of NEXT-day return by regime (wf label):")
    for nm, m_ in [("calm", ~hard_w), ("stress", hard_w)]: print("  ", nm, np.round(stats(r[m_]), 3))
    print("same, by FULL-SAMPLE label:")
    for nm, m_ in [("calm", ~hard_s), ("stress", hard_s)]: print("  ", nm, np.round(stats(r[m_]), 3))
    print("buy&hold", np.round(stats(r), 3),
          "| 1-P exposure wf", np.round(stats(r*(1-pw)), 3), "| full-sample (leaky)", np.round(stats(r*(1-ps)), 3))
    L = pd.read_csv(f"data/hmm_log_k{k}.csv", index_col=0, parse_dates=True)
    print("agreement of consecutive refits (last 252d) mean %.3f min %.3f" % (L["agree_prev"].mean(), L["agree_prev"].min()))
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i in range(k):
        ax[0].plot(L[f"vol_{i}"] * np.sqrt(252), label=f"state {i}"); ax[1].plot(L[f"stay_{i}"], label=f"state {i}")
    ax[0].set_title("Per-refit daily-return volatility of each state (annualised, %)"); ax[0].legend()
    ax[1].set_title("Per-refit persistence P(stay in state)"); ax[2].plot(L["agree_prev"]); ax[2].set_title("Agreement with previous refit's labels (last 252 days)")
    plt.tight_layout(); plt.savefig(f"figures/02_stability_k{k}.png", dpi=110); plt.close()
    print(L.iloc[[0, len(L)//4, len(L)//2, -1]].round(3).T.to_string())
