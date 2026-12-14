"""Export an identifier-free, eligible transfer cohort for aggregate-only evaluation."""
from datetime import datetime
from pathlib import Path

import pyarrow.dataset as ds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data" / "raw" / "karnataka_labeled.parquet"
OUTPUT = PROJECT_ROOT / "data" / "raw" / "transfer_evaluation.csv"
CATEGORIES = ["IPC s.302", "IPC s.498A"]
CORE_START = datetime(2013, 1, 1)
CORE_END = datetime(2017, 1, 1)
OUTPUT_COLUMNS = ["category", "dist_code", "type_name_s", "date_of_filing", "band"]


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Transfer source not found: {SOURCE}. Place the DDL-derived "
            "karnataka_labeled.parquet file there first."
        )

    dataset = ds.dataset(SOURCE, format="parquet")
    selected = dataset.to_table(
        columns=OUTPUT_COLUMNS,
        filter=(
            ds.field("category").isin(CATEGORIES)
            & (ds.field("eligible") == True)
            & (ds.field("date_of_filing") >= CORE_START)
            & (ds.field("date_of_filing") < CORE_END)
        ),
    )
    transfer = selected.to_pandas()
    transfer = transfer.sort_values(["category", "date_of_filing"], kind="stable")
    if transfer.empty:
        raise ValueError("No eligible transfer cases were found in the 2013-2016 cohort")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    transfer.to_csv(OUTPUT, index=False)
    print(f"saved {len(transfer):,} identifier-free transfer rows to {OUTPUT}")
    print(transfer.groupby("category", observed=True).size().to_string())


if __name__ == "__main__":
    main()
