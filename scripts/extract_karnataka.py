"""Stream the DDL cases archive and keep only Karnataka rows (state_code 03, CNR prefix KA).

Usage: python scripts/extract_karnataka.py [path/to/cases.tar.gz]
Writes data/karnataka_cases.parquet
"""
import sys
import tarfile
from pathlib import Path

import pandas as pd

ARCHIVE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "cases.tar.gz"
OUT = Path("data/karnataka_cases.parquet")
STATE_CODE = "03"
DATE_COLS = ["date_of_filing", "date_of_decision", "date_first_list", "date_last_list", "date_next_list"]
# Party gender and advocate gender columns are deliberately not kept (not used as features).
KEEP = [
    "ddl_case_id", "year", "dist_code", "court_no", "cino", "judge_position",
    "type_name", "purpose_name", "disp_name", *DATE_COLS,
]


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    frames = []
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for member in tar:
            if not member.name.endswith(".csv"):
                continue
            print("reading", member.name, flush=True)
            reader = pd.read_csv(tar.extractfile(member), dtype=str, chunksize=500_000)
            kept = 0
            for chunk in reader:
                rows = chunk[chunk["state_code"] == STATE_CODE]
                if rows.empty:
                    continue
                frames.append(rows[KEEP])
                kept += len(rows)
            print(f"  kept {kept:,} Karnataka rows", flush=True)

    df = pd.concat(frames, ignore_index=True)
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df.to_parquet(OUT, index=False)
    print(f"saved {len(df):,} rows to {OUT}")


if __name__ == "__main__":
    main()
