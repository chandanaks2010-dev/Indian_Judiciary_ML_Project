"""Export NI s.138 Karnataka cases with decoded disposal labels to data/ni138_disposal.csv.

Usage: python scripts/export_ni138_disposal.py [labeled.parquet] [disp_name_key.csv]

Requires the DDL intermediate Parquet from scripts/build_labels.py and the DDL
disp_name_key.csv (code meanings change by year, so the join is on year + code).
Only filing-time attributes and the decoded disposal label are kept; purpose_name,
listing dates and decision dates are deliberately excluded to avoid target leakage.
"""
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path.home() / "Downloads" / "ddl_justice_data"
OUT = Path("data/ni138_disposal.csv")
KEEP = [
    "ddl_case_id", "year", "dist_code", "district_name", "court_no", "judge_position",
    "type_name_s", "date_of_filing", "disp_name", "disp_name_s", "eligible", "bad_decision_date",
]


def main() -> None:
    parquet = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR / "karnataka_labeled.parquet"
    key_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DIR / "keys_csv" / "disp_name_key.csv"
    for path in (parquet, key_path):
        if not path.exists():
            raise SystemExit(f"Required file not found: {path}")

    df = pd.read_parquet(parquet)
    df = df.loc[df["category"] == "NI s.138"]
    key = pd.read_csv(key_path, dtype=str)[["year", "disp_name", "disp_name_s"]]
    key = key.drop_duplicates(["year", "disp_name"])
    merged = df.merge(key, on=["year", "disp_name"], how="left", validate="many_to_one")
    unmatched = int(merged["disp_name_s"].isna().sum())
    if unmatched:
        print(f"WARNING: {unmatched:,} rows have no decoded disp_name_s")
    merged = merged[KEEP]
    OUT.parent.mkdir(exist_ok=True)
    merged.to_csv(OUT, index=False)
    print(f"saved {len(merged):,} rows to {OUT}")


if __name__ == "__main__":
    main()
