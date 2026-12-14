"""Join Karnataka cases with decoded act/section/type text and label the target cohort."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.labels import derive_delay_labels
cases = pd.read_parquet("data/karnataka_cases.parquet")
acts = pd.read_parquet("data/karnataka_acts.parquet", columns=["ddl_case_id", "act", "section", "criminal"])
ak = pd.read_csv("data/keys_csv/act_key.csv", dtype=str)[["act", "act_s"]]
sk = pd.read_csv("data/keys_csv/section_key.csv", dtype=str)[["section", "section_s"]]
tk = pd.read_csv("data/keys_csv/type_name_key.csv", dtype=str).drop_duplicates(["year", "type_name"])[["year", "type_name", "type_name_s"]]
dk = pd.read_csv("data/keys_csv/cases_district_key.csv", dtype=str)
dk = dk[dk.state_code == "03"].drop_duplicates("dist_code")[["dist_code", "district_name"]]

df = (cases.merge(acts, on="ddl_case_id", how="left")
      .merge(ak.drop_duplicates("act"), on="act", how="left")
      .merge(sk.drop_duplicates("section"), on="section", how="left")
      .merge(tk, on=["year", "type_name"], how="left")
      .merge(dk, on="dist_code", how="left"))
for c in ["act_s", "section_s", "type_name_s"]:
    df[c] = df[c].fillna("").str.lower()

text = df.act_s + " " + df.section_s
ni = text.str.contains(r"negotiable|\bn\.?\s?i\.?\s*act|nia\b", regex=True) & text.str.contains("138")
ipc = df.act_s.str.contains(r"indian penal|\bipc\b", regex=True) | df.act_s.str.contains(r"\bipc\b|i\.p\.c", regex=True)
sec = df.section_s.str.replace(r"[^0-9a-z]", "", regex=True)
df["category"] = np.select(
    [ni, ipc & sec.str.match(r"^302($|[a-z]*)$") & (sec != "3020"), ipc & sec.str.match(r"^498a?$")],
    ["NI s.138", "IPC s.302", "IPC s.498A"], default="other")

labels = derive_delay_labels(df["date_of_filing"], df["date_of_decision"])
for column in labels:
    df[column] = labels[column]
df.to_parquet("data/karnataka_labeled.parquet", index=False)

e = df[df.eligible]
print("rows", len(df), "eligible", len(e), "bad decision dates", int(df.bad_decision_date.sum()))
print(df.category.value_counts().to_string())
print(pd.crosstab(e.category, e.band, margins=True).to_string())
print(pd.crosstab(e.category, e.band, normalize="index").round(3).to_string())
print(pd.crosstab(e.category, e.year).to_string())
