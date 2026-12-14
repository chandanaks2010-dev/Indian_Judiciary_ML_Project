"""Stream acts_sections.tar.gz and keep only Karnataka rows (ddl_case_id prefix 03-).

Writes data/karnataka_acts.parquet
"""
import tarfile
from pathlib import Path

import pandas as pd

ARCHIVE = Path("data/acts_sections.tar.gz")
OUT = Path("data/karnataka_acts.parquet")

frames = []
with tarfile.open(ARCHIVE, "r:gz") as tar:
    for member in tar:
        if not member.name.endswith(".csv"):
            continue
        for chunk in pd.read_csv(tar.extractfile(member), dtype=str, chunksize=1_000_000):
            frames.append(chunk[chunk["ddl_case_id"].str.startswith("03-")])

df = pd.concat(frames, ignore_index=True)
df.to_parquet(OUT, index=False)
print(f"saved {len(df):,} rows, {df.ddl_case_id.nunique():,} cases to {OUT}")
