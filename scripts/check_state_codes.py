"""Map DDL numeric state_code to the 2-letter CNR prefix in `cino` using one yearly file."""
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/cases_2018.csv"
counts = {}
for chunk in pd.read_csv(path, usecols=["state_code", "cino"], dtype=str, chunksize=1_000_000):
    key = chunk["state_code"] + "|" + chunk["cino"].str[:2]
    for k, v in key.value_counts().items():
        counts[k] = counts.get(k, 0) + v

table = pd.Series(counts).sort_index()
table.index = pd.MultiIndex.from_tuples([k.split("|") for k in table.index], names=["state_code", "cino_prefix"])
print(table.to_string())
