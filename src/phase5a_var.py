import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.regimes import make_obs, walk_forward
from src import var as V
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/raw/prices.csv", index_col=0, parse_dates=True)["nifty"].reindex(f.index)
r = np.log(px).diff(); nxt = f["fwd_ret_1d"]                      # nxt[t] = return of day t+1
obs = make_obs(f); start = pd.Timestamp("2008-11-03")
pd.set_option("display.width", 250)
F, tabs = {}, []
P = {}
for k in (2, 3):
    Pk, _, params = walk_forward(obs, k=k, n_init=5, return_params=True)
    P[k] = Pk.reindex(f.index); pa = P[k].values
    for a in (.95, .99):
        F[(f"regime_mixture_k{k}", a)] = V.var_mixture(pa, [dict(p, first=f.index.get_loc(obs.index[p["first"]]), last=f.index.get_loc(obs.index[p["last"]])) for p in params if p["first"] <= p["last"]], f.index, a, k)
sig_ewma = V.ewma_vol(r.fillna(0)); sig_vix = f["vix"] / 100 / np.sqrt(252)
sig_exp = r.expanding(250).std()
for a in (.95, .99):
    F[("hist_sim_500d", a)] = V.var_hist(r, a)
    F[("normal_expanding", a)] = V.var_normal_vol(sig_exp, a)
    F[("EWMA_normal", a)] = V.var_normal_vol(sig_ewma, a)
    F[("GARCH11_t", a)] = V.var_garch(r, a)
    F[("VIX_implied_normal", a)] = V.var_normal_vol(sig_vix, a)
pd.to_pickle(F, "data/var_forecasts.pkl")
stress = (P[2]["p1"] > .5)                                      # honest, filtered stress flag known at close t
for a in (.95, .99):
    rows = {}
    for (nm, aa), v in F.items():
        if aa != a: continue
        v = v.loc[start:]; rr = nxt.loc[start:]
        e = V.evaluate(rr, v, a)
        ok = rr.notna() & v.notna(); h = (rr < -v)[ok]; st = stress.loc[start:][ok]
        e["rate_in_stress"] = h[st].mean(); e["rate_in_calm"] = h[~st].mean(); e["n_stress"] = int(st.sum())
        rows[nm] = e
    t = pd.DataFrame(rows).T; t.to_csv(f"data/phase5a_var_{int(a*100)}.csv")
    print(f"\n=== {int(a*100)}% one-day VaR, out of sample from {start.date()} (nominal breach rate {1-a:.0%}) ===")
    print(t.astype({"n": int, "breaches": int}).round(4).to_string())
# common sample check + yearly breaches at 99%
names = ["hist_sim_500d", "EWMA_normal", "GARCH11_t", "VIX_implied_normal", "regime_mixture_k2", "regime_mixture_k3"]
yr = pd.DataFrame({n: ((nxt < -F[(n, .99)]) & F[(n, .99)].notna()).loc[start:].groupby(lambda d: d.year).sum() for n in names})
print("\n99% VaR breaches per year (expected ~2.5/yr)\n", yr.T.to_string())
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
w = slice("2019-10-01", "2020-12-31")
ax[0].plot(nxt.loc[w], c="grey", lw=.6, label="next-day return")
for n, c in [("hist_sim_500d", "tab:orange"), ("EWMA_normal", "tab:green"), ("regime_mixture_k2", "tab:blue")]:
    ax[0].plot(-F[(n, .99)].loc[w], c=c, lw=1.2, label=f"-VaR99 {n}")
ax[0].legend(fontsize=8); ax[0].set_title("99% VaR around the COVID crash: who adapts in time?")
for n, c in [("hist_sim_500d", "tab:orange"), ("EWMA_normal", "tab:green"), ("regime_mixture_k2", "tab:blue"), ("GARCH11_t", "tab:red")]:
    ax[1].plot((nxt < -F[(n, .99)]).astype(int).loc[start:].cumsum(), c=c, label=n)
ax[1].plot(np.arange(len(nxt.loc[start:])) * 0 + np.nan)
ax[1].plot(pd.Series(np.arange(len(nxt.loc[start:])) * .01, index=nxt.loc[start:].index), c="k", ls="--", label="expected (1%)")
ax[1].legend(fontsize=8); ax[1].set_title("Cumulative 99% VaR breaches"); plt.tight_layout(); plt.savefig("figures/05a_var.png", dpi=110)
