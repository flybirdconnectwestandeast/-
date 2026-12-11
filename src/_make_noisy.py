# -*- coding: utf-8 -*-
"""Build noise-perturbed copies of the Grocery dataset (Paper RQ3: Noise Robustness).

Injects 10%, 20%, and 30% random spurious user-item edges into train.csv (excluding
all ground-truth train/dev/test interactions), while keeping dev.csv and test.csv
unchanged. Also writes noisy_edges.csv for RQ6 rationale attention analysis.
"""
import os
import shutil

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "data", "Grocery_and_Gourmet_Food")
ROOT = os.path.join(BASE, "data")


def build_noisy(noise_rate: float, name: str, seed: int = 2026):
    dst = os.path.join(ROOT, name)
    os.makedirs(dst, exist_ok=True)

    tr = pd.read_csv(os.path.join(SRC, "train.csv"), sep="\t")
    dev = pd.read_csv(os.path.join(SRC, "dev.csv"), sep="\t")
    tst = pd.read_csv(os.path.join(SRC, "test.csv"), sep="\t")

    max_u = int(max(tr.user_id.max(), dev.user_id.max(), tst.user_id.max()))
    max_i = int(max(tr.item_id.max(), dev.item_id.max(), tst.item_id.max()))

    existing = set(zip(tr.user_id.astype(int), tr.item_id.astype(int)))
    existing |= set(zip(dev.user_id.astype(int), dev.item_id.astype(int)))
    existing |= set(zip(tst.user_id.astype(int), tst.item_id.astype(int)))

    n_noise = int(round(len(tr) * noise_rate))
    rng = np.random.RandomState(seed + int(round(noise_rate * 100)))

    noise_u, noise_i = [], []
    added = set()
    while len(noise_u) < n_noise:
        batch_n = (n_noise - len(noise_u)) * 2
        cand_u = rng.randint(1, max_u + 1, size=batch_n)
        cand_i = rng.randint(1, max_i + 1, size=batch_n)
        for u, it in zip(cand_u.tolist(), cand_i.tolist()):
            pair = (u, it)
            if pair not in existing and pair not in added:
                added.add(pair)
                noise_u.append(u)
                noise_i.append(it)
                if len(noise_u) >= n_noise:
                    break

    noise_times = rng.choice(tr["time"].values, size=n_noise, replace=True)
    noise_df = pd.DataFrame({
        "user_id": noise_u,
        "item_id": noise_i,
        "time": noise_times,
    })
    for col in tr.columns:
        if col not in noise_df.columns:
            noise_df[col] = tr[col].iloc[0]
    noise_df = noise_df[tr.columns]

    tr_noisy = pd.concat([tr, noise_df], ignore_index=True)
    tr_noisy.sort_values(by=["user_id", "time"], inplace=True)
    tr_noisy.to_csv(os.path.join(dst, "train.csv"), sep="\t", index=False)

    noise_df[["user_id", "item_id"]].to_csv(os.path.join(dst, "noisy_edges.csv"), sep="\t", index=False)

    for fname in ("dev.csv", "test.csv", "item_meta.csv"):
        src_f = os.path.join(SRC, fname)
        if os.path.exists(src_f):
            shutil.copy(src_f, os.path.join(dst, fname))

    pkl_path = os.path.join(dst, "BaseReader.pkl")
    if os.path.exists(pkl_path):
        os.remove(pkl_path)

    print(f"{name}: train {len(tr)} + {n_noise} noisy edges -> {len(tr_noisy)} (+{noise_rate:.0%})")


if __name__ == "__main__":
    for rate, ds_name in [(0.1, "Grocery_noise10"), (0.2, "Grocery_noise20"), (0.3, "Grocery_noise30")]:
        build_noisy(rate, ds_name)
