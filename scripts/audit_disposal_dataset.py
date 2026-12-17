"""Generate the disposal dataset audit (reports/disposal/dataset_audit.md + CSVs).

Usage: python scripts/audit_disposal_dataset.py [labeled.parquet] [keys_csv_dir]
Reads the DDL labeled Parquet (the only source of disp_name/purpose_name) and key files.
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disposal_category.config import MIN_CLASS_ROWS, NO_DISPOSITION_LABEL, REPORTS_DIR

DEFAULT_DIR = Path.home() / "Downloads" / "ddl_justice_data"


def main() -> None:
    parquet = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR / "karnataka_labeled.parquet"
    keys = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DIR / "keys_csv"
    for path in (parquet, keys / "disp_name_key.csv", keys / "purpose_name_key.csv"):
        if not path.exists():
            raise SystemExit(f"Required file not found: {path}")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet)
    df = df.loc[df["category"] == "NI s.138"].copy()
    original_columns = df.shape[1]
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df.ddl_case_id.duplicated().sum())
    disp_key = pd.read_csv(keys / "disp_name_key.csv", dtype=str)[["year", "disp_name", "disp_name_s"]]
    purpose_key = pd.read_csv(keys / "purpose_name_key.csv", dtype=str)[["year", "purpose_name", "purpose_name_s"]]
    df = df.merge(disp_key.drop_duplicates(["year", "disp_name"]), on=["year", "disp_name"], how="left")
    df = df.merge(purpose_key.drop_duplicates(["year", "purpose_name"]), on=["year", "purpose_name"], how="left")

    df["disp_name"].value_counts(dropna=False).rename_axis("disp_name").reset_index(name="rows").to_csv(
        REPORTS_DIR / "audit_disp_name_codes.csv", index=False)
    eligible = df[df.eligible & ~df.bad_decision_date]
    labels = pd.concat(
        [df["disp_name_s"].value_counts(dropna=False).rename("all_rows"),
         eligible["disp_name_s"].value_counts(dropna=False).rename("eligible_rows")], axis=1,
    ).fillna(0).astype(int).rename_axis("disp_name_s")
    labels["insufficient"] = labels["eligible_rows"] < MIN_CLASS_ROWS
    labels.reset_index().to_csv(REPORTS_DIR / "audit_disp_name_labels.csv", index=False)
    df["purpose_name"].value_counts(dropna=False).rename_axis("purpose_name").reset_index(name="rows").to_csv(
        REPORTS_DIR / "audit_purpose_name_codes.csv", index=False)
    purpose_decoded = df["purpose_name_s"].value_counts(dropna=False).rename_axis("purpose_name_s").reset_index(name="rows")
    purpose_decoded.to_csv(REPORTS_DIR / "audit_purpose_name_labels.csv", index=False)

    dtypes = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()})
    dtypes["missing_pct"] = (dtypes["missing"] / len(df) * 100).round(2)
    dtypes.rename_axis("column").reset_index().to_csv(REPORTS_DIR / "audit_columns.csv", index=False)
    pending = df[df.disp_name_s == NO_DISPOSITION_LABEL]

    lines = [
        "# Disposal dataset audit (NI s.138, Karnataka)",
        "",
        f"- Source: DDL labeled Parquet `{parquet.name}` filtered to category 'NI s.138'; keys: `disp_name_key.csv`, `purpose_name_key.csv`.",
        f"- Total records: {len(df):,}; total columns in Parquet: {original_columns} (plus 2 decoded label columns)",
        f"- Fully duplicated records: {duplicate_rows:,}; duplicated ddl_case_id: {duplicate_ids:,}",
        f"- Required columns present: disp_name={'disp_name' in df}, purpose_name={'purpose_name' in df}, "
        f"date_of_filing={'date_of_filing' in df}, date_of_decision={'date_of_decision' in df}",
        f"- Unique raw `disp_name` codes: {df.disp_name.nunique()}; unique decoded labels: {df.disp_name_s.nunique()} (codes are year-specific; decode with year + code)",
        f"- Unique raw `purpose_name` codes: {df.purpose_name.nunique()}; decoded labels: {df.purpose_name_s.nunique()}; missing purpose_name: {int(df.purpose_name.isna().sum()):,}",
        f"- Rows labelled `{NO_DISPOSITION_LABEL}`: {len(pending):,} ({pending.date_of_decision.isna().mean():.1%} have no decision date)",
        f"- Eligible (3-year follow-up, valid dates) rows: {len(eligible):,}",
        f"- Labels with < {MIN_CLASS_ROWS} eligible rows (insufficient): {', '.join(labels.index[labels.insufficient].astype(str))}",
        "",
        "## Column types and missing values", "", dtypes.to_markdown(),
        "", "## Decoded disp_name labels (frequency and eligible-row frequency)", "", labels.to_markdown(),
        "", "## Top 40 decoded purpose_name labels", "", purpose_decoded.head(40).to_markdown(index=False),
        "", "Full tables: `audit_*.csv` in this folder.",
    ]
    (REPORTS_DIR / "dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", REPORTS_DIR / "dataset_audit.md")


if __name__ == "__main__":
    main()
