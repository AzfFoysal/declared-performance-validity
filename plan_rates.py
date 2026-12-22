"""Worked audit-rate planning examples for the paper (Section 4.7).

labels needed  L = n0 + k * n*,  n* = log(1/delta) / KL(p1 || eps*),
with p1 = eps* + Delta the smallest violation the provider commits to detect.
k = 2.2 (median overhead of the plug-in test in our runs, results/rate_rule.csv) and k = 4.5 (largest overhead seen
among settings detected in >= 90% of runs). Audit rate r0 = L / (D * N), where D is the
maximum tolerated detection time (months) and N the monthly volume.
"""
import numpy as np
import pandas as pd

DELTA, N0 = 0.05, 20
kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
rows = []
for name, acc_decl, tol, gap, vol in (
        ("screening classifier, high accuracy", 0.963, 0.02, 0.05, 2000),
        ("readmission model (this paper)", 0.665, 0.02, 0.05, 1500),
        ("readmission model, small violation", 0.665, 0.02, 0.02, 1500)):
    eps = 1 - acc_decl + tol
    p1 = eps + gap
    n = np.log(1 / DELTA) / kl(p1, eps)
    for k in (2.2, 4.5):
        L = N0 + k * n
        for D in (3, 6):
            rows.append({"setting": name, "declared_acc": acc_decl, "tolerance": tol,
                         "violation_to_detect": gap, "eps_star": round(eps, 3), "n_star": round(n),
                         "k": k, "labels_needed": round(L), "months_D": D, "monthly_volume": vol,
                         "audit_rate": L / (D * vol)})
df = pd.DataFrame(rows)
df.to_csv("results/rate_planning.csv", index=False)
print(df.round(4).to_string())
