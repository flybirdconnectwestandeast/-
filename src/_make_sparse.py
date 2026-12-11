# -*- coding: utf-8 -*-
"""Build stratified sparsified copies of the Grocery dataset (training interactions only).

Unlike blind uniform edge dropping (which leaves many low-degree users with 0 training
interactions, turning sparsity evaluation into cold-start evaluation), this script
guarantees at least 1 training interaction per user while matching the target overall
edge drop fraction (20%, 50%, 80%). Dev/test splits remain identical.
"""
import os
import shutil

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "data", "Grocery_and_Gourmet_Food")
ROOT = os.path.join(BASE, "data")


def build_sparse(drop_frac: float, name: str, seed: int = 0):
    dst = os.path.join(ROOT, name)
    os.makedirs(dst, exist_ok=True)
    tr = pd.read_csv(os.path.join(SRC, "train.csv"), sep="\t")
    dev = pd.read_csv(os.path.join(SRC, "dev.csv"), sep="\t")
    tst = pd.read_csv(os.path.join(SRC, "test.csv"), sep="\t")

    n_total = len(tr)
    target_keep = int(round(n_total * (1.0 - drop_frac)))

    rng = np.random.RandomState(seed)
    # Step 1: guarantee 1 random interaction per user in train
    guaranteed_idx = []
    for _, grp in tr.groupby("user_id", sort=True):
        idxs = grp.index.values
        guaranteed_idx.append(int(rng.choice(idxs)))
    guaranteed_set = set(guaranteed_idx)

    if target_keep < len(guaranteed_idx):
        raise ValueError(f"target_keep={target_keep} < num_users={len(guaranteed_idx)}")

    # Step 2: sample remaining edges uniformly without replacement
    remaining_pool = np.array([idx for idx in tr.index.values if idx not in guaranteed_set])
    extra_needed = target_keep - len(guaranteed_idx)
    extra_idx = rng.choice(remaining_pool, size=extra_needed, replace=False) if extra_needed > 0 else np.array([], dtype=int)

    keep_indices = np.sort(np.concatenate([np.array(guaranteed_idx, dtype=int), extra_idx]))
    tr_sparse = tr.loc[keep_indices].reset_index(drop=True)
    tr_sparse.to_csv(os.path.join(dst, "train.csv"), sep="\t", index=False)

    for fname in ("dev.csv", "test.csv", "item_meta.csv"):
        src_f = os.path.join(SRC, fname)
        if os.path.exists(src_f):
            shutil.copy(src_f, os.path.join(dst, fname))

    pkl_path = os.path.join(dst, "BaseReader.pkl")
    if os.path.exists(pkl_path):
        os.remove(pkl_path)

    all_u = len(set(tr.user_id) | set(dev.user_id) | set(tst.user_id))
    all_i = len(set(tr.item_id) | set(dev.item_id) | set(tst.item_id))
    actual_drop = 1.0 - len(tr_sparse) / n_total
    print(f"{name}: train {n_total} -> {len(tr_sparse)} (drop={actual_drop:.2%}, "
          f"active train users={tr_sparse.user_id.nunique()}/{tr.user_id.nunique()}, "
          f"active train items={tr_sparse.item_id.nunique()}/{tr.item_id.nunique()}, "
          f"train density={len(tr_sparse) / (all_u * all_i):.6f})")


if __name__ == "__main__":
    for frac, ds_name in [(0.2, "Grocery_sp20"), (0.5, "Grocery_sp50"), (0.8, "Grocery_sp80")]:
        build_sparse(frac, ds_name, seed=0)
