"""Export first-listing dates for the NI s.138 Karnataka subset to data/ni138_first_listing.csv.

The first-listing date is a fixed historical date. Last/next listing dates and purpose are
extraction-time snapshots and are deliberately not exported.

Usage: python scripts/export_first_listing.py [path/to/ni138_karnataka_full.csv]
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path.home() / "Downloads" / "ddl_justice_data" / "ni138_karnataka_full.csv"
)
CASES = PROJECT_ROOT / "data" / "ni138_karnataka.csv"
OUT = PROJECT_ROOT / "data" / "ni138_first_listing.csv"


def main() -> None:
    case_ids = pd.read_csv(CASES, usecols=["ddl_case_id"], dtype=str)["ddl_case_id"]
    source = pd.read_csv(SOURCE, usecols=["ddl_case_id", "date_first_list"], dtype=str)
    subset = source.loc[source["ddl_case_id"].isin(case_ids)].drop_duplicates("ddl_case_id")
    if len(subset) != case_ids.nunique():
        raise ValueError(f"Matched {len(subset):,} of {case_ids.nunique():,} case ids")
    subset["date_first_list"] = pd.to_datetime(subset["date_first_list"], errors="coerce").dt.date
    subset.to_csv(OUT, index=False)
    print(f"saved {len(subset):,} rows to {OUT}")


if __name__ == "__main__":
    main()
