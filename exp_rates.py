"""How many audited labels does detection take, and how should audit rates be chosen?

Compares the labels the plug-in betting test actually used after a change (median delay x
audit rate, fixed-rate policies) with the oracle value n* = log(1/delta)/KL(p || eps*) from
Proposition 2, across the simulation effect-size grid and the readmission case study.
Writes results/rate_rule.csv.
"""
import numpy as np
import pandas as pd

DELTA, BURN = 0.05, 20


def kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


rows = []
eff = pd.read_csv("results/effect_size.csv")
for _, r in eff.iterrows():
    if not r.policy.startswith("fixed"):
        continue
    rate = 0.01 if "1%" in r.policy and "10%" not in r.policy else 0.10
    eps, p = (1 - 0.963) + 0.02, 1 - r.post_accuracy
    if p <= eps:
        continue
    nstar = np.log(1 / DELTA) / kl(p, eps)
    rows.append({"study": "simulation", "post_accuracy": r.post_accuracy, "policy": r.policy,
                 "eps_star": eps, "p_after": p, "n_star_oracle": nstar,
                 "labels_after_change": r.median_delay * rate, "detection_rate": r.detection_rate})
rm = pd.read_csv("results/readmission_main.csv")
meta = pd.read_json("results/readmission_meta.json")
for _, r in rm.iterrows():
    if not r.policy.startswith("fixed") or r.scenario not in ("age_abrupt", "source_er"):
        continue
    rate = 0.01 if r.policy == "fixed 1%" else 0.10
    study = "age" if r.scenario == "age_abrupt" else "source"
    eps, p = 1 - r.declared + r.tolerance, 1 - meta[study]["acc_post_pool"]
    nstar = np.log(1 / DELTA) / kl(p, eps)
    rows.append({"study": f"readmission/{r.scenario}", "post_accuracy": 1 - p, "policy": r.policy,
                 "eps_star": eps, "p_after": p, "n_star_oracle": nstar,
                 "labels_after_change": r.median_delay * rate, "detection_rate": r.detection_rate})
df = pd.DataFrame(rows)
df["ratio"] = (df.labels_after_change - BURN).clip(lower=1) / df.n_star_oracle
df.to_csv("results/rate_rule.csv", index=False)
print(df.round(3).to_string())
ok = df[(df.detection_rate >= 0.9)]
print("median ratio (detection >= 90%):", ok.ratio.median().round(2), "IQR", ok.ratio.quantile([.25, .75]).round(2).tolist())
