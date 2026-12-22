"""Sensitivity of the credit delay results to the assumed charge-off lag (3, 5, 8 months
after the last payment). Writes results/credit_lag_sensitivity.csv."""
import sys
import numpy as np
import pandas as pd
import exp_credit as C
from monitor import AuditPolicy, run_general

C.setup(sys.argv[1])
G = C.G
d = G["d"]
last = pd.to_datetime(d.last_pymnt_d, format="%b-%y", errors="coerce").fillna(d.issue)
origin = pd.Timestamp("2010-01-01")
rows = []
for lag in (3, 5, 8):
    res = np.where(d.y == 1, last + pd.DateOffset(months=lag), last)
    res_m = C.months_since(pd.Series(pd.to_datetime(res)), origin).values.astype(float)
    res_m = np.maximum(res_m, G["issue_m"])
    for seg in (36, 60):
        dep = G["dep"][G["term"][G["dep"]] == seg]
        for feed in ("arrival", "audit"):
            for rate, reps in ((0.2, 300), (1.0, 1)):
                rng = np.random.default_rng(lag * 100 + seg)
                pol = AuditPolicy(base_rate=rate, two_tier=False, check_every=10**8)
                t = [run_general(G["brier"][dep], np.zeros(len(dep)), eps_star=G["declared"] + C.TOL,
                                 delta=C.DELTA, tier1=lambda w: 0.0, level=1.0, policy=pol, rng=rng,
                                 arrival=res_m[dep], feed=feed)["rejected_at"] for _ in range(reps)]
                rej = [x for x in t if x is not None]
                rows.append({"chargeoff_lag_months": lag, "term": seg, "feed": feed, "audit_rate": rate,
                             "invalidation_rate": len(rej) / len(t),
                             "median_month": float(np.median(rej)) if rej else None})
                print(rows[-1])
pd.DataFrame(rows).to_csv("results/credit_lag_sensitivity.csv", index=False)
