"""Export the NI s.138 Karnataka subset to data/ni138_karnataka.csv (trimmed, no post-filing process fields).

Requires data/karnataka_labeled.parquet from scripts/build_labels.py.
"""
import pandas as pd

KEEP = [
    "ddl_case_id", "dist_code", "district_name", "court_no", "judge_position", "type_name", "type_name_s",
    "date_of_filing", "date_of_decision", "delay_days", "band", "eligible", "bad_decision_date",
]

df = pd.read_parquet("data/karnataka_labeled.parquet")
subset = df.loc[df.category == "NI s.138", KEEP]
subset.to_csv("data/ni138_karnataka.csv", index=False)
print(f"saved {len(subset):,} rows ({int(subset.eligible.sum()):,} eligible) to data/ni138_karnataka.csv")
