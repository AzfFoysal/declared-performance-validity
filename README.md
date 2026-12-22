# Declared-Performance Validity

Code for the working paper *When the World Changes but the Model Doesn't: Distribution Shift as a Blind Spot in AI Compliance, and a Statistical Framework for Declared-Performance Validity*.

AI regulation asks providers to declare how accurate a system is (EU AI Act Art. 15(3)) and re-assesses the system when the system is modified (Art. 3(23), 43(4)). When the deployment population drifts instead, the declared figure can become false with no modification at all. The only route left is corrective action once a provider has "reason to consider" non-conformity (Art. 20), and nothing says what evidence counts. This repository turns that phrase into a test.

## The idea in one paragraph

A declaration is valid until a pre-registered sequential test on randomly audited labels rejects the hypothesis that deployed error stays within the declared error plus a tolerance. The test is a "testing by betting" monitor (Timans et al., UAI 2025), so the chance of ever raising a false alarm is at most delta over the whole deployment. Labels are expensive, so a label-free accuracy estimate (ATC, Garg et al., ICLR 2022) decides how often to audit, never whether the declaration has failed. Items are always chosen for audit uniformly at random, which keeps the guarantee intact.

## Repository layout

| Path | What it is |
| --- | --- |
| `monitor.py` | Betting risk monitor (Tier 2), ATC estimator (Tier 1), audit policy, stream runner |
| `simulate.py` | Stylised classifier and scenario definitions used by the simulations |
| `experiments.py` | All simulation experiments in the paper (main table, sensitivity, label delay, effect size, false-alarm level, trajectories) |
| `case_digits.py` | Real-classifier study: neural network on UCI handwritten digits under sensor noise, blur, camera shift, gradual noise and a labeling-convention change |
| `label_free_verdict.py` | Baseline that uses the label-free estimate itself as the verdict (no labels) |
| `figures.py` | Paper figures from the results files |
| `case_study.py` | Runs the monitor on real model outputs (`outputs.npz`) |
| `thesis_integration/export_outputs.py` | Exports 27-class aligned predictions from the plant-disease thesis model (PlantVillage to PlantDoc) |
| `results/` | Result files behind every table and figure: `main.csv`, `sensitivity.csv`, `label_delay.csv`, `effect_size.csv`, `delta.csv` (simulations), `digits.csv` (real classifier), `label_free_verdict.csv` (baseline). `simulation_results.csv` is an earlier standalone run of `simulate.py` with different seeds and is not used in the paper |
| `tests/` | Checks of the false-alarm bound, detection, ATC, label savings, class mapping and masking |
| `docs/literature_log.xlsx` | Annotated literature log (20 papers, legal sources, reading queue) |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q          # 7 tests, about 20 seconds
python experiments.py        # about 3 minutes on 2 cores; writes results/*.csv
python case_digits.py        # about 7 minutes; writes results/digits*.{csv,json}
python label_free_verdict.py # about 8 minutes; writes results/label_free_verdict.csv
python figures.py            # writes paper/figures/*.pdf
```

## Simulation results (results/main.csv)

All random seeds are fixed, so every script reproduces the paper's numbers exactly.

Declared accuracy 96.3%, tolerance 2 points (violation below 94.3%), delta = 0.05, 20,000-item streams, change at item 5,000, 300 runs per cell. Each cell: detection rate · median delay in items · mean labels used.

| Scenario | Fixed 1% audits | Two-tier 1% to 10% | Fixed 10% audits |
| --- | --- | --- | --- |
| No shift, false alarms | 0.0% · 201 labels | 0.0% · 237 labels | 0.0% · 2,001 labels |
| On the boundary (94.3%), false alarms | 0.3% | 1.0% | 3.0% |
| Abrupt covariate shift to 78% | 100% · 6,417 · 118 | 100% · 874 · 128 | 100% · 934 · 593 |
| Gradual covariate shift to 78% | 58% · 10,471 · 185 | 100% · 4,501 · 566 | 100% · 4,480 · 1,157 |
| Mild covariate shift to 92.5% | 2% · 12,585 · 201 | 50% · 8,416 · 1,202 | 44% · 8,125 · 1,701 |
| Concept drift to 78% | 99% · 6,207 · 115 | 99% · 5,477 · 130 | 100% · 910 · 597 |

Under covariate shift the two-tier design matches the 10% policy's delay with 15% to 49% of its labels. Under concept drift, where confidence does not change, the label-free tier is blind and detection relies on the 1% random-audit floor, which is why that floor must stay above zero.

## Real-classifier results (results/digits.csv)

Declared accuracy 97.2% (clean test set), violation level 95.2%, 300 runs per condition. No policy raised a false alarm in any condition. Median items to invalidation (mean labels):

| Condition | Deployed | Fixed 1% | Two-tier, relative trigger | Fixed 10% |
| --- | --- | --- | --- | --- |
| Sensor noise | 79.8% | 6,494 (118) | 885 (128) | 918 (593) |
| Focus drift | 84.9% | 9,046 (153) | 1,282 (172) | 1,354 (642) |
| Camera shift, 1 px | 46.5% | 1,801 (69) | 412 (78) | 306 (531) |
| Gradual noise | 66.3% | 8,053 (161) | 3,191 (392) | 3,131 (1,114) |
| Labeling convention (concept drift) | 77.7% | 5,591 (105) | 4,902 (118) | 881 (586) |

The relative trigger compares the label-free estimate with its own reading on clean test data; an absolute trigger fired constantly on clean data because the estimator read 2 points low, which cost labels but never produced a false finding.

## Label-free verdict baseline (results/label_free_verdict.csv)

What happens if the label-free estimate decides the finding instead of only setting the audit rate? It is re-checked about 78 times per stream with no error control, so ordinary fluctuations eventually cross the trigger. Share of streams with a false finding:

| Condition | Label-free verdict | Two-tier test |
| --- | --- | --- |
| Simulation, no shift | 75.3% | 0.0% |
| Simulation, on the boundary | 100% | 1.0% |
| Digits, clean, absolute trigger | 100% | 0.0% |
| Digits, clean, relative trigger | 75.7% | 0.0% |

Label-free signals may direct attention, but they may not decide.

## Real-data studies (revision, December 2026)

Two public data sets with natural shifts, in domains the EU AI Act treats as high-risk or that are regulated as medical devices. The data files are not redistributed; download them from the original sources and pass the paths.

| Script | Data | Writes |
|---|---|---|
| `exp_readmission.py diabetic_data.csv` | Diabetes 130-US hospitals 1999-2008 (UCI; 101,766 encounters) | `readmission_main.csv`, `declared_uncertainty.csv`, `readmission_stability.csv`, `readmission_label_free.csv` |
| `exp_credit.py lending_club.db` | Lending Club 2007-2011 loans with final status (39,717 loans; sqlite table `loans`) | `credit_main.csv`, `credit_horizon.csv`, `credit_summary.json` |
| `exp_credit_lag.py lending_club.db` | as above | `credit_lag_sensitivity.csv` (charge-off assumed 3, 5 or 8 months after last payment) |
| `exp_rates.py`, `plan_rates.py` | results files | `rate_rule.csv`, `rate_planning.csv` |
| `figures_v2.py` | results files | `figures/fig_readmission_run.pdf`, `figures/fig_credit_timeline.pdf` |

`monitor.run_general` generalises the monitor to any loss in [0, 1] (e.g. the Brier score), arbitrary label-free Tier-1 signals, per-item outcome arrival times (fed in audit order or in arrival order) and selectively observed outcomes.

## Plant-disease case study (in progress)

On the machine that holds the trained model and data, from the root of the thesis repository:

```bash
python thesis_integration/export_outputs.py --model hybrid \
    --weights checkpoints/hybrid_full_seed42.pth --data_dir data --out outputs.npz
python case_study.py outputs.npz
```

The export keeps only the 27 classes shared by PlantVillage and PlantDoc in every split and masks the other 11 before the argmax, so the declared (lab) and deployed (field) accuracies are measured on the same label set. It stops with a clear error if any class name fails to match.

## Key references

- Timans, Verma, Nalisnick, Naesseth. On Continuous Monitoring of Risk Violations under Unknown Shift. UAI 2025.
- Garg, Balakrishnan, Lipton, Neyshabur, Sedghi. Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR 2022.
- Waudby-Smith, Ramdas. Estimating means of bounded random variables by betting. JRSS-B 2024.
- Regulation (EU) 2024/1689 (AI Act), Articles 3(23), 13, 15, 20, 43(4), 72.

## Author

Md Abu Zehad Foysal, Troy University. Contact: md.zehad.foysal@gmail.com
