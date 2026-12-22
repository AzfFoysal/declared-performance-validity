"""Real-data case study 2: consumer credit (Lending Club loans issued 2007-2011).

A default model (gradient boosting) is developed on loans issued 2007-2009, when Lending
Club offered only 36-month loans, and its Brier score is declared on held-out loans from that
period. It is then applied to every loan issued from January 2010 to December 2011, in the
real order of issue. In May 2010 Lending Club introduced 60-month loans; the model never saw
one. Outcomes (charged off / fully paid) and the dates they became known are real.

Questions
  1. Delayed, outcome-dependent labels: charged-off loans resolve months or years before
     loans that are repaid. Does feeding labels in the order they arrive break the false-alarm
     guarantee, and what does waiting cost?
  2. Aggregate vs. subgroup declarations: the aggregate Brier score stays within the
     declaration; the 60-month segment does not.
  3. Selective labels: if outcomes are observed only for applicants the model approves, what
     can a random audit test?
Usage: python exp_credit.py <lending_club.db>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from monitor import AuditPolicy, run_general
from realdata import load_lending_club

OUT = "results"
TOL, DELTA, REPS = 0.02, 0.05, 300
G = {}


def months_since(ts, origin):
    return (ts.dt.year - origin.year) * 12 + (ts.dt.month - origin.month)


def setup(path):
    d, X = load_lending_club(path)
    dev = (d.issue.dt.year <= 2009).values
    idx = np.where(dev)[0]
    rng = np.random.default_rng(3)
    rng.shuffle(idx)
    fit, dec = idx[:int(.7 * len(idx))], idx[int(.7 * len(idx)):]
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    m.fit(X.iloc[fit], d.y.iloc[fit])
    p = m.predict_proba(X)[:, 1]
    y = d.y.values
    brier = (p - y) ** 2
    origin = pd.Timestamp("2010-01-01")
    dep = np.where((d.issue >= origin).values)[0]                  # in issue order
    issue_m = months_since(d.issue, origin).values.astype(float)
    res_m = months_since(pd.to_datetime(d.resolved), origin).values.astype(float)
    res_m = np.maximum(res_m, issue_m)                             # never before issue
    approve_cut = float(np.quantile(p[dec], 0.80))                 # hypothetical screen
    G.update(X=X, d=d, p=p, y=y, brier=brier, dec=dec, dep=dep, issue_m=issue_m, res_m=res_m,
             term=d.term_m.values, approve=p <= approve_cut, cut=approve_cut,
             declared=float(brier[dec].mean()), n_dec=len(dec))
    G["declared_approved"] = float(brier[dec][G["approve"][dec]].mean())


def summary():
    d, b, dep, term, ap = G["d"], G["brier"], G["dep"], G["term"], G["approve"]
    def stats(mask):
        return {"n": int(mask.sum()), "default_rate": float(G["y"][mask].mean()),
                "brier": float(b[mask].mean())}
    depm = np.zeros(len(b), bool); depm[dep] = True
    decm = np.zeros(len(b), bool); decm[G["dec"]] = True
    rows = {
        "declaration set (2007-09)": stats(decm),
        "declaration set, approved": stats(decm & ap),
        "deployment 2010-11, all": stats(depm),
        "deployment, 36-month": stats(depm & (term == 36)),
        "deployment, 60-month": stats(depm & (term == 60)),
        "deployment, approved": stats(depm & ap),
        "deployment, 60-month approved": stats(depm & ap & (term == 60)),
    }
    delay = G["res_m"][dep] - G["issue_m"][dep]
    yy = G["y"][dep]
    rows["label delay months (median), charged off"] = float(np.median(delay[yy == 1]))
    rows["label delay months (median), fully paid"] = float(np.median(delay[yy == 0]))
    rows["first 60-month loan (months since Jan 2010)"] = float(G["issue_m"][dep][term[dep] == 60].min())
    rows["approval cut (predicted default)"] = G["cut"]
    rows["declared brier"] = G["declared"]
    rows["declared brier, approved"] = G["declared_approved"]
    rows["n declaration"] = G["n_dec"]
    return rows


def cell(args):
    """segment: 'all', '36' or '60'; feed: 'arrival' or 'audit'; rate: audit share; selective:
    audits only among approved loans; declared: which declared figure is tested."""
    segment, feed, rate, selective, declared_key, reps, seed = args
    rng = np.random.default_rng(seed)
    dep = G["dep"]
    if segment in ("36", "60"):
        dep = dep[G["term"][dep] == int(segment)]
    loss, arr = G["brier"][dep], G["res_m"][dep]
    mask = G["approve"][dep] if selective else None
    eps = G[declared_key] + TOL
    pol = AuditPolicy(base_rate=rate, two_tier=False, check_every=10_000_000)
    times, labels = [], []
    for _ in range(reps if rate < 1 else 1):
        out = run_general(loss, np.zeros(len(loss)), eps_star=eps, delta=DELTA,
                          tier1=lambda w: 0.0, level=1.0, policy=pol, rng=rng,
                          arrival=arr, feed=feed, audit_mask=mask)
        times.append(out["rejected_at"]); labels.append(out["audits"])
    rej = [t for t in times if t is not None]
    n = len(times)
    return {"segment": segment, "feed": feed, "audit_rate": rate, "selective": selective,
            "declared_tested": declared_key, "eps_star": eps, "runs": n,
            "invalidation_rate": len(rej) / n,
            "median_month": float(np.median(rej)) if rej else None,
            "q25_month": float(np.percentile(rej, 25)) if rej else None,
            "q75_month": float(np.percentile(rej, 75)) if rej else None,
            "true_segment_brier": float(loss.mean() if mask is None else loss[mask].mean()),
            "median_labels": float(np.median(labels))}


def main(path):
    os.makedirs(OUT, exist_ok=True)
    setup(path)
    s = summary()
    print(json.dumps(s, indent=1))
    json.dump(s, open(f"{OUT}/credit_summary.json", "w"), indent=1)
    seed = iter(range(70_000, 99_999))
    jobs = []
    for segment in ("all", "36", "60"):
        for feed in ("arrival", "audit"):
            for rate in (0.05, 0.2, 1.0):
                jobs.append((segment, feed, rate, False, "declared", REPS, next(seed)))
    for segment in ("all", "60"):
        for declared_key in ("declared", "declared_approved"):
            jobs.append((segment, "audit", 0.2, True, declared_key, REPS, next(seed)))
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(cell, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/credit_main.csv", index=False)
    print(df.to_string())
    horizon_study()



def horizon_study(path_unused=None, horizons=(12, 18, 24), tol=0.01, reps=REPS, seed=123):
    """Declare the Brier score of 'charged off within h months of issue'. Every label is then
    known exactly h months after issue: the delay no longer depends on the outcome."""
    d, y, res, iss = G["d"], G["y"], G["res_m"], G["issue_m"]
    X = G["X"]
    dev = (d.issue.dt.year <= 2009).values
    idx = np.where(dev)[0]
    r = np.random.default_rng(3); r.shuffle(idx)
    fit, dec = idx[:int(.7 * len(idx))], idx[int(.7 * len(idx)):]
    rows = []
    rng = np.random.default_rng(seed)
    for h in horizons:
        yh = ((y == 1) & (res - iss <= h)).astype(int)
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
        m.fit(X.iloc[fit], yh[fit])
        p = m.predict_proba(X)[:, 1]
        b = (p - yh) ** 2
        declared = float(b[dec].mean())
        for segment in ("all", "60"):
            dep = G["dep"] if segment == "all" else G["dep"][G["term"][G["dep"]] == 60]
            for rate in (0.2, 1.0):
                pol = AuditPolicy(base_rate=rate, two_tier=False, check_every=10_000_000)
                times = []
                for _ in range(reps if rate < 1 else 1):
                    out = run_general(b[dep], np.zeros(len(dep)), eps_star=declared + tol,
                                      delta=DELTA, tier1=lambda w: 0.0, level=1.0, policy=pol,
                                      rng=rng, arrival=iss[dep] + h, feed="audit")
                    times.append(out["rejected_at"])
                rej = [t for t in times if t is not None]
                rows.append({"horizon_months": h, "segment": segment, "audit_rate": rate,
                             "declared_brier": declared, "tolerance": tol,
                             "segment_brier": float(b[dep].mean()),
                             "segment_event_rate": float(yh[dep].mean()),
                             "invalidation_rate": len(rej) / len(times),
                             "median_month": float(np.median(rej)) if rej else None,
                             "q25_month": float(np.percentile(rej, 25)) if rej else None,
                             "q75_month": float(np.percentile(rej, 75)) if rej else None})
                print(rows[-1])
    pd.DataFrame(rows).to_csv(f"{OUT}/credit_horizon.csv", index=False)
    return rows


if __name__ == "__main__":
    main(sys.argv[1])
