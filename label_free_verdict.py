"""Baseline: use the label-free estimate (ATC) itself as the verdict.

The declaration is declared invalid the first time the Tier 1 estimate (last 500
confidences, checked every 250 items) falls below the trigger level. No labels are used.
This is what a provider would do if label-free monitoring decided the finding.
Writes results/label_free_verdict.csv.
"""
import csv
import numpy as np
import simulate as S
import case_digits as D

REPS, B, L = 300, 250, 500


def first_fire(conf, level, atc):
    for start in range(L, len(conf), B):
        if atc.estimate(conf[start - L:start]) < level:
            return start
    return None


def summarise(fires, t_cross):
    early = sum(f is not None and (t_cross is None or f < t_cross) for f in fires)
    det = [f - t_cross for f in fires if f is not None and t_cross is not None and f >= t_cross]
    return early / len(fires), (len(det) / len(fires) if t_cross is not None else None), \
        (float(np.median(det)) if det else None)


rows = []
# ---- simulation: ATC fitted as in experiments.py, absolute trigger at violation level
from experiments import ATC, t_cross_of
rng = np.random.default_rng(424242)
level = 1 - S.EPS_STAR
for sc in S.SCENARIOS:
    m, b = S.schedule(sc)
    tc = t_cross_of(sc, m, b, S.TOL)
    fires = [first_fire(S.draw_stream(m, b, rng)[0], level, ATC) for _ in range(REPS)]
    fa, dr, md = summarise(fires, tc)
    rows.append({"study": "simulation", "condition": sc, "trigger": "absolute",
                 "false_alarm_rate": fa, "detection_rate": dr, "median_delay": md})
    print(rows[-1])
# ---- digits: absolute and relative triggers
rng = np.random.default_rng(777)
viol = D.DECLARED - D.TOL
for cond in D.CONDS:
    if cond == "clean":
        tc = None
    elif cond == "gradual_noise":       # same grid method as case_digits.py
        sevs = np.linspace(0, 0.4, 41); accs = []
        for s_ in sevs:
            idx = rng.integers(0, len(D.IMG), 20_000)
            im = np.clip(D.IMG[idx] + rng.normal(0, s_, D.IMG[idx].shape), 0, 1)
            accs.append((D.clf.predict(im.reshape(20_000, -1)) == D.yte[idx]).mean())
        tc = int(D.T0 + sevs[np.argmax(np.array(accs) < viol)] / 0.4 * D.T_RAMP)
        print("gradual crossing at", tc)
    else:
        tc = D.T0
    confs = [D.draw(cond, rng)[0] for _ in range(REPS)]
    for trig, lev in (("absolute", viol), ("relative", D.ATC_REF - D.TOL)):
        fires = [first_fire(c, lev, D.atc) for c in confs]
        fa, dr, md = summarise(fires, tc)
        rows.append({"study": "digits", "condition": cond, "trigger": trig,
                     "false_alarm_rate": fa, "detection_rate": dr, "median_delay": md})
        print(rows[-1])
with open("results/label_free_verdict.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
