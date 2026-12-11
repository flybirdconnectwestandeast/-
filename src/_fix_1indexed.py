# -*- coding: utf-8 -*-
"""Idempotently convert 0-indexed datasets (lastfm, ifashion, Yelp) to ReChorus 1-indexed format.

ReChorus reserves ID 0 as padding / candidate slot 0 (see BaseReader.py, BaseModel.py,
and BaseRunner.predict). Having user_id=0 or item_id=0 causes item 0 to never be sampled
as negative during training and overwrites column 0 (ground-truth score) with -inf during
test_all=1 evaluation for any user who interacted with item 0.
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(BASE, "data")
DATASETS = ["lastfm", "ifashion", "Yelp"]


def fix_dataset(name: str):
    ds_dir = os.path.join(DATA_ROOT, name)
    if not os.path.isdir(ds_dir):
        print(f"[skip] {name}: directory not found")
        return

    splits = {}
    for sp in ("train", "dev", "test"):
        p = os.path.join(ds_dir, f"{sp}.csv")
        if not os.path.isfile(p):
            print(f"[skip] {name}: missing {sp}.csv")
            return
        splits[sp] = pd.read_csv(p, sep="\t")

    min_u = min(int(df["user_id"].min()) for df in splits.values())
    min_i = min(int(df["item_id"].min()) for df in splits.values())

    if min_u >= 1 and min_i >= 1:
        max_u = max(int(df["user_id"].max()) for df in splits.values())
        max_i = max(int(df["item_id"].max()) for df in splits.values())
        print(f"[ok]   {name}: already 1-indexed (users 1..{max_u}, items 1..{max_i})")
        return

    u_shift = 1 - min_u if min_u < 1 else 0
    i_shift = 1 - min_i if min_i < 1 else 0
    for sp, df in splits.items():
        df["user_id"] = df["user_id"].astype(int) + u_shift
        df["item_id"] = df["item_id"].astype(int) + i_shift
        df.to_csv(os.path.join(ds_dir, f"{sp}.csv"), sep="\t", index=False)

    pkl_path = os.path.join(ds_dir, "BaseReader.pkl")
    if os.path.exists(pkl_path):
        os.remove(pkl_path)

    max_u = max(int(df["user_id"].max()) for df in splits.values())
    max_i = max(int(df["item_id"].max()) for df in splits.values())
    print(f"[fixed] {name}: shifted user_id by +{u_shift}, item_id by +{i_shift} -> "
          f"users 1..{max_u}, items 1..{max_i} (removed stale BaseReader.pkl)")


if __name__ == "__main__":
    for ds in DATASETS:
        fix_dataset(ds)
