# -*- coding: utf-8 -*-
"""Build sparsified copies of the Grocery dataset (training interactions only).

Used for the "lambda_1 vs data density" study: dev/test are kept identical so the
evaluation protocol is unchanged; only the training graph is thinned by random
interaction removal.
"""
import os
import shutil

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "data", "Grocery_and_Gourmet_Food")
ROOT = os.path.join(BASE, "data")

for frac, name in [(0.5, "Grocery_sp50"), (0.8, "Grocery_sp80")]:
    dst = os.path.join(ROOT, name)
    os.makedirs(dst, exist_ok=True)
    tr = pd.read_csv(os.path.join(SRC, "train.csv"), sep="\t")
    rng = np.random.RandomState(0)
    keep = rng.rand(len(tr)) >= frac          # drop `frac` of the training interactions
    tr2 = tr.loc[keep].copy()
    tr2.to_csv(os.path.join(dst, "train.csv"), sep="\t", index=False)
    for sp in ("dev", "test"):
        shutil.copy(os.path.join(SRC, sp + ".csv"), os.path.join(dst, sp + ".csv"))
    n_u, n_i = len(set(tr2.user_id)), len(set(tr2.item_id))
    print("%s: train %d -> %d (users %d, items %d, density %.4f)"
          % (name, len(tr), len(tr2), n_u, n_i, len(tr2) / (14681 * 8713)))
