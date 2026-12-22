"""Real-data case study 1: 30-day-and-later hospital readmission (Diabetes 130-US hospitals).

A gradient-boosted readmission model is developed and its accuracy declared on one patient
population, then deployed on a stream whose population changes. The patients, model inputs,
predictions and outcomes are real; only the order in which patients arrive is constructed.

Scenarios (stream of T = 20,000 patients, change at patient 5,000)
  no_shift        held-out patients from the development population (under 60)
  age_abrupt      model developed on patients under 60; from patient 5,000 all patients are
                  60 or older (e.g. roll-out to a hospital serving an older population)
  age_gradual     share of patients aged 60+ rises linearly from 0 to 1 over 10,000 patients
  source_er       a second model developed on patients admitted by physician referral, then
                  used for patients admitted through the emergency department (small shift)

Also: (a) declared accuracy estimated from a finite test set (point estimate vs. Clopper-
Pearson lower bound), (b) stability of the verdict across audit samples for one fixed
stream, with a bootstrap diagnostic computable from a single audit sample, and (c) the
label-free verdict baseline. Usage: python exp_readmission.py <diabetic_data.csv>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier

from monitor import ATCEstimator, AuditPolicy, BettingRiskMonitor, run_general
from realdata import load_readmission

OUT = "results"
T, T0, RAMP = 20_000, 5_000, 10_000
TOL, DELTA, REPS = 0.02, 0.05, 300
POL = {
    "fixed 1%": AuditPolicy(base_rate=0.01, two_tier=False),
    "two-tier 1% -> 10%": AuditPolicy(base_rate=0.01, alert_rate=0.10, two_tier=True),
    "fixed 10%": AuditPolicy(base_rate=0.10, two_tier=False),
}


def cp_lower(k, n, alpha=0.05):
    """One-sided Clopper-Pearson lower confidence bound for a proportion."""
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


class Study:
    """A model, its declaration and the patient pools it is deployed on."""

    def __init__(self, d, X, dev_mask, post_mask, seed):
        rng = np.random.default_rng(seed)
        idx = np.where(dev_mask)[0]
        rng.shuffle(idx)
        n = len(idx)
        self.fit_i, self.dec_i, self.pre_i = idx[:int(.6 * n)], idx[int(.6 * n):int(.8 * n)], idx[int(.8 * n):]
        self.post_i = np.where(post_mask & ~dev_mask)[0]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        m.fit(X.iloc[self.fit_i], d.y.iloc[self.fit_i])
        p = m.predict_proba(X)[:, 1]
        self.conf = np.maximum(p, 1 - p)
        self.correct = ((p > 0.5) == d.y.values).astype(float)
        self.declared = float(self.correct[self.dec_i].mean())
        self.n_dec = len(self.dec_i)
        self.lcb = cp_lower(int(self.correct[self.dec_i].sum()), self.n_dec)
        self.atc = ATCEstimator().fit(self.conf[self.dec_i], self.correct[self.dec_i] > 0)
        self.ref = self.atc.estimate(self.conf[self.dec_i])     # Tier 1 reading at declaration
        self.acc_pre = float(self.correct[self.pre_i].mean())
        self.acc_post = float(self.correct[self.post_i].mean())

    def tier1(self, w):
        return 1.0 - self.atc.estimate(w)

    def stream(self, kind, rng):
        pre = rng.choice(self.pre_i, T)                       # with replacement
        if kind == "no_shift":
            return pre
        post = rng.choice(self.post_i, T, replace=len(self.post_i) < T)
        t = np.arange(T)
        if kind.endswith("gradual"):
            frac = np.clip((t - T0) / RAMP, 0, 1)
            take_post = rng.random(T) < frac
        else:
            take_post = t >= T0
        return np.where(take_post, post, pre)

    def t_cross(self, kind, declared, tol):
        viol = declared - tol
        if kind == "no_shift" or self.acc_post >= viol:
            return None
        if kind.endswith("gradual"):
            f = (self.acc_pre - viol) / (self.acc_pre - self.acc_post)
            return int(T0 + max(f, 0) * RAMP)
        return T0


STUDIES = {}


def setup(path):
    d, X = load_readmission(path)
    age = d.age_n.values
    src = d.admission_source_id.values
    STUDIES["age"] = Study(d, X, age < 60, age >= 60, seed=1)
    STUDIES["source"] = Study(d, X, src == 1, src == 7, seed=2)
    return d


def one_cell(args):
    study, kind, pname, declared, tol, reps, seed = args
    S = STUDIES[study]
    rng = np.random.default_rng(seed)
    pol = POL[pname]
    tc = S.t_cross(kind, declared, tol)
    eps = 1 - declared + tol
    level = 1 - (S.ref - tol)
    rej = early = 0
    delays, labels = [], []
    for _ in range(reps):
        items = S.stream(kind, rng)
        out = run_general(1 - S.correct[items], S.conf[items], eps_star=eps, delta=DELTA,
                          tier1=S.tier1, level=level, policy=pol, rng=rng)
        labels.append(out["audits"])
        ta = out["rejected_at"]
        if ta is not None:
            rej += 1
            if tc is None or ta < tc:
                early += 1
            else:
                delays.append(ta - tc)
    dl = np.array(delays) if delays else np.array([np.nan])
    return {"study": study, "scenario": kind, "policy": pname, "declared": declared,
            "tolerance": tol, "t_cross": tc,
            "false_alarm_rate": early / reps,
            "detection_rate": None if tc is None else (rej - early) / reps,
            "median_delay": float(np.nanmedian(dl)), "q25_delay": float(np.nanpercentile(dl, 25)),
            "q75_delay": float(np.nanpercentile(dl, 75)), "mean_labels": float(np.mean(labels))}


def declared_uncertainty(args):
    """No shift. Declaration from a fresh test sample of size n; truth = pooled held-out
    accuracy. Returns the share of runs in which the declaration is invalidated."""
    n, tol, rule, reps, seed = args
    S = STUDIES["age"]
    rng = np.random.default_rng(seed)
    pop = np.concatenate([S.dec_i, S.pre_i])
    pol = POL["fixed 10%"]                                    # most labels = most power
    rej = 0
    for _ in range(reps):
        test = rng.choice(pop, n, replace=False)
        k = int(S.correct[test].sum())
        dec = k / n if rule == "point" else cp_lower(k, n)
        items = rng.choice(pop, T)
        out = run_general(1 - S.correct[items], S.conf[items], eps_star=1 - dec + tol,
                          delta=DELTA, tier1=S.tier1, level=1.0, policy=pol, rng=rng)
        rej += out["rejected_at"] is not None
    return {"n_test": n, "tolerance": tol, "rule": rule, "invalidation_rate": rej / reps,
            "true_accuracy": float(S.correct[pop].mean())}


def boot_reject(losses, eps, B, rng):
    """Bootstrap diagnostic from ONE audit sample: resample the audited losses (iid, random
    order) and rerun the test; share of resamples that reject."""
    if len(losses) == 0:
        return 0.0
    hits = 0
    for _ in range(B):
        mon = BettingRiskMonitor(eps_star=eps, delta=DELTA)
        for z in rng.choice(losses, len(losses)):
            if mon.update(float(z)):
                hits += 1
                break
    return hits / B


def stability(args):
    """One fixed stream; redraw the audit sample `R` times."""
    study, kind, pname, R, seed = args
    S = STUDIES[study]
    rng = np.random.default_rng(seed)
    items = S.stream(kind, rng)
    eps = 1 - S.declared + TOL
    level = 1 - (S.ref - TOL)
    times, boots = [], []
    loss = 1 - S.correct[items]
    for r in range(R):
        out = run_general(loss, S.conf[items], eps_star=eps, delta=DELTA,
                          tier1=S.tier1, level=level, policy=POL[pname], rng=rng)
        times.append(out["rejected_at"])
        if r < 20:          # bootstrap diagnostic computed from this single audit sample
            boots.append(boot_reject(loss[out["order"]], eps, 200, rng))
    rejected = [t for t in times if t is not None]
    return {"study": study, "scenario": kind, "policy": pname, "audit_samples": R,
            "share_invalidated": len(rejected) / R,
            "median_time": float(np.median(rejected)) if rejected else None,
            "q05_time": float(np.percentile(rejected, 5)) if rejected else None,
            "q95_time": float(np.percentile(rejected, 95)) if rejected else None,
            "bootstrap_share_mean": float(np.mean(boots)) if boots else None,
            "bootstrap_share_min": float(np.min(boots)) if boots else None,
            "bootstrap_share_max": float(np.max(boots)) if boots else None}


def label_free(args):
    study, kind, reps, seed = args
    S = STUDIES[study]
    rng = np.random.default_rng(seed)
    tc = S.t_cross(kind, S.declared, TOL)
    level = S.ref - TOL
    early = det = 0
    for _ in range(reps):
        conf = S.conf[S.stream(kind, rng)]
        fire = next((s for s in range(500, T, 250) if S.atc.estimate(conf[s - 500:s]) < level), None)
        if fire is not None:
            if tc is None or fire < tc:
                early += 1
            else:
                det += 1
    return {"study": study, "scenario": kind, "false_alarm_rate": early / reps,
            "detection_rate": None if tc is None else det / reps}


def main(path):
    os.makedirs(OUT, exist_ok=True)
    setup(path)
    meta = {k: {"declared": S.declared, "n_declared": S.n_dec, "lcb95": S.lcb,
                "acc_pre_pool": S.acc_pre, "acc_post_pool": S.acc_post,
                "n_fit": len(S.fit_i), "n_pre_pool": len(S.pre_i), "n_post_pool": len(S.post_i),
                "atc_reference": S.ref} for k, S in STUDIES.items()}
    print(json.dumps(meta, indent=1))
    json.dump(meta, open(f"{OUT}/readmission_meta.json", "w"), indent=1)
    seed = iter(range(50_000, 99_999))
    with Pool(os.cpu_count()) as pool:
        jobs = []
        for study, kinds in (("age", ["no_shift", "age_abrupt", "age_gradual"]),
                             ("source", ["no_shift", "source_er"])):
            S = STUDIES[study]
            for kind in kinds:
                for pname in POL:
                    jobs.append((study, kind, pname, S.declared, TOL, REPS, next(seed)))
        rows = pool.map(one_cell, jobs)
        pd.DataFrame(rows).to_csv(f"{OUT}/readmission_main.csv", index=False)
        print(pd.DataFrame(rows).to_string())

        jobs = [(n, tol, rule, 300, next(seed)) for n in (300, 1000, 3000)
                for tol in (0.0, 0.01, 0.02) for rule in ("point", "lcb")]
        rows = pool.map(declared_uncertainty, jobs)
        pd.DataFrame(rows).to_csv(f"{OUT}/declared_uncertainty.csv", index=False)
        print(pd.DataFrame(rows).to_string())

        jobs = [(s, k, p, 1000, next(seed)) for s, k in (("age", "age_abrupt"), ("age", "age_gradual"),
                                                          ("source", "source_er"), ("age", "no_shift"))
                for p in ("fixed 1%", "two-tier 1% -> 10%", "fixed 10%")]
        rows = pool.map(stability, jobs)
        pd.DataFrame(rows).to_csv(f"{OUT}/readmission_stability.csv", index=False)
        print(pd.DataFrame(rows).to_string())

        jobs = [(s, k, REPS, next(seed)) for s, k in (("age", "no_shift"), ("age", "age_abrupt"),
                                                      ("age", "age_gradual"), ("source", "no_shift"),
                                                      ("source", "source_er"))]
        rows = pool.map(label_free, jobs)
        pd.DataFrame(rows).to_csv(f"{OUT}/readmission_label_free.csv", index=False)
        print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
