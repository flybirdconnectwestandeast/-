# -*- coding: utf-8 -*-
"""Diagnose ReChorus test_all masking + compute the PAPER's per-user metric."""
import pickle, os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(BASE, "data", "lastfm", "BaseReader.pkl")
corpus = pickle.load(open(CORPUS, "rb"))
print("n_users=%d n_items=%d" % (corpus.n_users, corpus.n_items))

test = pd.read_csv(os.path.join(BASE, "data", "lastfm", "test.csv"), sep="\t")
dev = pd.read_csv(os.path.join(BASE, "data", "lastfm", "dev.csv"), sep="\t")

u0 = test[test.user_id == 0].item_id.tolist()
print("\nuser0 test items (first 10):", u0[:10])
print("in train_clicked_set[0]:", [i in corpus.train_clicked_set[0] for i in u0[:10]])
print("in residual_clicked_set[0]:", [i in corpus.residual_clicked_set[0] for i in u0[:10]])
print("len(train_clicked[0])=%d len(residual_clicked[0])=%d" % (
    len(corpus.train_clicked_set[0]), len(corpus.residual_clicked_set[0])))

# So: is the TARGET item masked by the test_all logic?
tgt = test[test.user_id == 0].item_id.iloc[0]
masked = tgt in (corpus.train_clicked_set[0] | corpus.residual_clicked_set[0])
print("\nTARGET item %d masked in test_all? %s" % (tgt, masked))

# ---- paper protocol: per-user Recall@20 / NDCG@20, mask TRAIN only ----
print("\n" + "=" * 60)
print("Paper-style metric from saved ReChorus rec CSV")
print("=" * 60)
rec = pd.read_csv(os.path.join(BASE, "log", "GFormer", "GFormer__lastfm__0__lr=0", "rec-GFormer-test.csv"), sep="\t")
print("rec rows:", len(rec))
first_items = eval(rec.rec_items.iloc[0])
print("user0 top-20 rec:", first_items[:20])
print("user0 test items present in top-20:",
      sorted(set(first_items[:20]) & set(u0)))
