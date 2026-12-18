import time, numpy as np, pandas as pd
from src.regimes import make_obs, walk_forward, full_sample
f = pd.read_csv("data/features.csv", index_col=0, parse_dates=True)
obs = make_obs(f)
print("obs", obs.index.min().date(), obs.index.max().date(), len(obs))
for k in (2, 3):
    t = time.time()
    P, log = walk_forward(obs, k=k, min_train=252, n_init=5)
    S, m = full_sample(obs, k=k)
    P.to_csv(f"data/regime_wf_k{k}.csv"); S.to_csv(f"data/regime_full_k{k}.csv"); log.to_csv(f"data/hmm_log_k{k}.csv")
    print(f"k={k}: {len(log)} refits in {time.time()-t:.0f}s; first OOS day {P.dropna().index[0].date()}")
    print("full-sample params: vol per state", np.sqrt([c[0,0] for c in m.covars_]).round(2),
          "mean ret %", m.means_[:,0].round(3), "stay", np.diag(m.transmat_).round(3))
