"""Figures for the revised paper (real-data case studies).

  fig_readmission_run.pdf  one deployment of the readmission model when the patient
                           population ages (age_abrupt): accuracy, audit rate, test wealth
  fig_credit_timeline.pdf  Lending Club: monthly Brier score by loan term, and when each
                           monitoring design reaches a verdict
Usage: python figures_v2.py <diabetic_data.csv> <lending_club.db>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import exp_credit as C
import exp_readmission as R
from monitor import run_general

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e3e3e3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"      # validated categorical slots 1-3
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def fig_readmission(path):
    R.setup(path)
    S = R.STUDIES["age"]
    eps, level = 1 - S.declared + R.TOL, 1 - (S.ref - R.TOL)
    # selection rule, stated in the caption: the first stream seed whose two-tier detection
    # delay lies inside the interquartile range of the 300 runs in results/readmission_main.csv
    rm = pd.read_csv("results/readmission_main.csv")
    row = rm[(rm.study == "age") & (rm.scenario == "age_abrupt") & (rm.policy == "two-tier 1% -> 10%")].iloc[0]
    for seed in range(2027, 2127):
        items = S.stream("age_abrupt", np.random.default_rng(seed))
        loss, conf = 1 - S.correct[items], S.conf[items]
        r = run_general(loss, conf, eps_star=eps, delta=R.DELTA, tier1=S.tier1, level=level,
                        policy=R.POL["two-tier 1% -> 10%"], rng=np.random.default_rng(11))
        if r["rejected_at"] is not None and row.q25_delay <= r["rejected_at"] - R.T0 <= row.q75_delay:
            break
    print("figure stream seed", seed)
    runs = {}
    for name, seed in (("two-tier 1% -> 10%", 11), ("fixed 1%", 11)):
        runs[name] = run_general(loss, conf, eps_star=eps, delta=R.DELTA, tier1=S.tier1,
                                 level=level, policy=R.POL[name],
                                 rng=np.random.default_rng(seed), trace=True)
    fig, ax = plt.subplots(3, 1, figsize=(5.2, 5.0), sharex=True,
                           gridspec_kw={"height_ratios": [1.3, 0.7, 1.1], "hspace": 0.35})
    a = ax[0]
    a.axvspan(R.T0, R.T, color=GRID, alpha=0.6, lw=0)
    roll = pd.Series(1 - loss).rolling(1000).mean()
    a.plot(np.arange(R.T), roll, color=INK2, lw=1.0, label="true accuracy (1,000-patient window)")
    est = [(s, S.atc.estimate(conf[s - 500:s])) for s in range(500, R.T, 250)]
    a.plot([s for s, _ in est], [e for _, e in est], color=S1, lw=1.1,
           label="label-free estimate (ATC), Tier 1")
    a.axhline(S.declared, color=INK, lw=0.9)
    a.axhline(S.declared - R.TOL, color=INK, lw=0.9, ls="--")
    a.text(R.T - 150, S.declared + 0.006, f"declared {S.declared*100:.1f}%", ha="right", fontsize=7)
    a.text(R.T - 150, S.declared - R.TOL - 0.028, f"violation level {(S.declared-R.TOL)*100:.1f}%",
           ha="right", fontsize=7)
    a.set_ylim(0.45, 0.74); a.set_ylabel("accuracy")
    a.legend(loc="lower left", fontsize=6.5)
    a.set_title("(a) Patients aged 60+ arrive from patient 5,000; the declaration stays", loc="left")
    b = ax[1]
    for name, col, ls in (("two-tier 1% -> 10%", S1, "-"), ("fixed 1%", S2, "--")):
        r = runs[name]["rates"]
        b.step([t for t, _ in r] + [R.T], [v * 100 for _, v in r] + [r[-1][1] * 100],
               where="post", color=col, ls=ls, lw=1.2, label=name.replace(" -> ", " to "))
    b.set_ylim(0, 11.5); b.set_yticks([0, 5, 10]); b.set_ylabel("audit rate (%)")
    b.legend(loc="center right", fontsize=6.5, ncol=2)
    b.set_title("(b) Tier 1 raises the audit rate; it never decides", loc="left")
    c = ax[2]
    for name, col, ls in (("two-tier 1% -> 10%", S1, "-"), ("fixed 1%", S2, "--")):
        w = runs[name]["wealth_trace"]
        c.plot([t for t, _ in w], [max(v, 1e-3) for _, v in w], color=col, ls=ls, lw=1.2)
        ra = runs[name]["rejected_at"]
        if ra is not None:
            c.plot([ra], [1 / R.DELTA], "o", ms=4, color=col)
            c.annotate(f"invalid at patient {int(ra):,}", (ra, 1 / R.DELTA), xytext=(ra - 6200, 70),
                       fontsize=6.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    c.axhline(1 / R.DELTA, color=INK, lw=0.9, ls="--")
    c.text(200, 1 / R.DELTA * 1.35, r"reject at $1/\delta=20$", fontsize=7)
    c.set_yscale("log"); c.set_ylim(0.05, 300); c.set_ylabel("test wealth (log)")
    c.set_xlabel("patient in deployment stream"); c.set_xlim(0, R.T)
    c.set_title("(c) The test on audited outcomes decides", loc="left")
    fig.savefig(f"{OUT}/fig_readmission_run.pdf")
    plt.close(fig)
    return {k: v["rejected_at"] for k, v in runs.items()}


def fig_credit(path):
    C.setup(path)
    G = C.G
    dep = G["dep"]
    df = pd.DataFrame({"m": G["issue_m"][dep], "b": G["brier"][dep], "t": G["term"][dep]})
    eps = G["declared"] + C.TOL
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 1.05})
    a = ax[0]
    allm = df.groupby("m").b.mean()
    m36 = df[df.t == 36].groupby("m").b.mean()
    m60 = df[df.t == 60].groupby("m").b.mean()
    a.plot(m36.index, m36.values, color=S1, lw=1.4, marker="o", ms=2.2, label="36-month loans")
    a.plot(m60.index, m60.values, color=S2, lw=1.4, marker="o", ms=2.2, ls="--", label="60-month loans")
    a.plot(allm.index, allm.values, color=INK2, lw=1.0, label="all loans")
    a.axhline(G["declared"], color=INK, lw=0.9)
    a.axhline(eps, color=INK, lw=0.9, ls="--")
    a.text(1.01, G["declared"], f"declared\n{G['declared']:.3f}", transform=a.get_yaxis_transform(),
           va="center", fontsize=6.5)
    a.text(1.01, eps + 0.006, f"violation\nlevel {eps:.3f}", transform=a.get_yaxis_transform(),
           va="center", fontsize=6.5)
    a.set_xticks([0, 6, 12, 18, 23]); a.set_xticklabels(["Jan 10", "Jul 10", "Jan 11", "Jul 11", "Dec 11"])
    a.set_ylabel("Brier score (month of issue)"); a.set_xlabel("issue month")
    a.legend(loc="upper left", fontsize=6.5)
    a.set_title("(a) A new product, unseen by the model", loc="left")
    b = ax[1]
    cm = pd.read_csv("results/credit_main.csv")
    hz = pd.read_csv("results/credit_horizon.csv")
    def full(seg, feed):
        r = cm[(cm.segment.astype(str) == seg) & (cm.feed == feed) & (cm.audit_rate == 1.0) & (~cm.selective)]
        return float(r.median_month.iloc[0]) if r.invalidation_rate.iloc[0] > 0 else None
    rows = [
        ("36-mo, arrival order", full("36", "arrival"), S2, "x", "false finding"),
        ("36-mo, audit order", None, S1, "o", "no finding (correct)"),
        ("60-mo, arrival order", full("60", "arrival"), S2, "x", "biased test"),
        ("60-mo, audit order", full("60", "audit"), S1, "o", ""),
        ("60-mo, 18-month outcome", float(hz[(hz.horizon_months == 18) & (hz.segment.astype(str) == "60") & (hz.audit_rate == 1.0)].median_month.iloc[0]), S3, "s", ""),
    ]
    for i, (lab, mth, col, mk, note) in enumerate(rows):
        y = len(rows) - 1 - i
        if mth is not None:
            b.plot([mth], [y], mk, color=col, ms=6, mew=1.6)
            b.text(mth + 2, y, f"month {int(mth)}" + (f" ({note})" if note else ""), va="center", fontsize=6.5)
        else:
            b.text(2, y, note, va="center", fontsize=6.5)
    b.set_yticks(range(len(rows))); b.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.5)
    b.set_xlim(0, 100); b.set_xticks([0, 24, 48, 72, 96]); b.set_xticklabels(["2010", "2012", "2014", "2016", "2018"])
    b.set_xlabel("verdict date (all outcomes used)")
    b.grid(axis="y", visible=False)
    b.set_title("(b) When each design reaches a verdict", loc="left")
    fig.savefig(f"{OUT}/fig_credit_timeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    print(fig_readmission(sys.argv[1]))
    fig_credit(sys.argv[2])
    print(os.listdir(OUT))
