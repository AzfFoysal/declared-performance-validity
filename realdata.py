"""Loaders for the two real-data case studies.

Hospital readmission: "Diabetes 130-US hospitals for years 1999-2008" (Strack et al.,
  BioMed Research International 2014; UCI Machine Learning Repository). 101,766 inpatient
  encounters with diabetes at 130 US hospitals. Outcome: readmission (any, <30 or >30 days).
  We keep the first encounter of each patient and drop encounters that ended in death or
  hospice, as Strack et al. do, so that outcomes are independent and observable.

Consumer credit: Lending Club loans issued 2007-2011 with final status (39,717 loans, the
  widely used public extract). Outcome: charged off vs fully paid. Loans still current are
  dropped. Only information available at origination is used as features.

File paths are passed in; the data files are not redistributed with this repository.
"""
import sqlite3

import numpy as np
import pandas as pd

DEATH_HOSPICE = [11, 13, 14, 19, 20, 21]   # discharge_disposition_id (Strack et al. 2014)


def _icd9_group(code):
    s = str(code)
    if s.startswith(("V", "E")):
        return "other"
    try:
        v = float(s)
    except ValueError:
        return "missing"
    if 390 <= v <= 459 or v == 785:
        return "circulatory"
    if 460 <= v <= 519 or v == 786:
        return "respiratory"
    if 520 <= v <= 579 or v == 787:
        return "digestive"
    if int(v) == 250:
        return "diabetes"
    if 800 <= v <= 999:
        return "injury"
    if 710 <= v <= 739:
        return "musculoskeletal"
    if 580 <= v <= 629 or v == 788:
        return "genitourinary"
    if 140 <= v <= 239:
        return "neoplasms"
    return "other"


def load_readmission(path):
    d = pd.read_csv(path)
    d = d.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    d = d[~d.discharge_disposition_id.isin(DEATH_HOSPICE)].reset_index(drop=True)
    d["y"] = (d.readmitted != "NO").astype(int)
    d["age_n"] = d.age.str.extract(r"\[(\d+)").astype(float)
    d["dx1"] = d.diag_1.map(_icd9_group)
    num = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
           "age_n"]
    cat = ["race", "gender", "A1Cresult", "max_glu_serum", "insulin", "change", "diabetesMed",
           "metformin", "dx1", "admission_type_id", "discharge_disposition_id"]
    X = pd.concat([d[num].astype(float), pd.get_dummies(d[cat].astype(str)).astype(float)],
                  axis=1)
    return d, X


def load_lending_club(path):
    con = sqlite3.connect(path)
    d = pd.read_sql("select * from loans", con)
    con.close()
    d = d[d.loan_status.isin(["Fully Paid", "Charged Off"])].copy()
    d["issue"] = pd.to_datetime(d.issue_d)
    d["y"] = (d.loan_status == "Charged Off").astype(int)
    d["term_m"] = d.term.str.extract(r"(\d+)").astype(int)
    # when the outcome becomes known: payoff (last payment) for paid loans; for charged-off
    # loans, Lending Club charges off at 150 days past due, i.e. about five months after the
    # last payment received (issue date if no payment was ever made)
    last = pd.to_datetime(d.last_pymnt_d, format="%b-%y", errors="coerce")
    base = last.fillna(d.issue)
    d["resolved"] = np.where(d.y == 1, base + pd.DateOffset(months=5), base)
    d["resolved"] = pd.to_datetime(d["resolved"])
    d["revol_util_n"] = pd.to_numeric(d.revol_util.astype(str).str.rstrip("%"), errors="coerce")
    d["emp_n"] = d.emp_length.astype(str).str.extract(r"(\d+)").astype(float)
    ecl = pd.to_datetime(d.earliest_cr_line, format="%b-%y", errors="coerce")
    d["cr_age"] = (d.issue - ecl).dt.days / 365.25
    d["subg"] = d.sub_grade.astype("category").cat.codes
    num = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs",
           "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "total_acc", "revol_util_n",
           "emp_n", "cr_age", "subg"]
    cat = ["home_ownership", "verification_status", "purpose"]
    X = pd.concat([d[num].astype(float), pd.get_dummies(d[cat]).astype(float)], axis=1)
    d = d.sort_values("issue", kind="stable")
    X = X.loc[d.index]
    return d.reset_index(drop=True), X.reset_index(drop=True)
