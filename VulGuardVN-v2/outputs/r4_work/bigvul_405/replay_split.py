"""Replay the original Big-Vul commit split from the raw CSV (procedure of cpu_followups/bigvul_audit.py, 2026-12-11).

Keys are "project:commit" over MSR_data_cleaned.csv, sorted by pandas groupby; 10% of them (4,058 // 10 = 405) are drawn
with numpy.random.default_rng(42).choice(..., replace=False). Writes project,commit,role for every commit.
Usage: python replay_split.py MSR_data_cleaned.csv roles_replayed.csv
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1:3]
d = pd.read_csv(src, usecols=["commit_id", "project", "vul"], dtype={"commit_id": str, "project": str})
d["project"] = d.project.fillna(""); d["commit_id"] = d.commit_id.fillna("")
d["key"] = d.project + ":" + d.commit_id
keys = d.groupby("key").vul.agg(["size", "sum"]).index.to_numpy()
test = set(np.random.default_rng(42).choice(keys, size=len(keys) // 10, replace=False))
roles = d[["project", "commit_id", "key"]].drop_duplicates().rename(columns={"commit_id": "commit"})
roles["role"] = np.where(roles.key.isin(test), "test", "train")
roles[["project", "commit", "role"]].to_csv(out, index=False)
print("commits", len(roles), "test", int((roles.role == "test").sum()), "numpy", np.__version__, "pandas", pd.__version__)
