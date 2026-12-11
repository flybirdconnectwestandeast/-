# -*- coding: utf-8 -*-
"""Batch full-catalog All-Rank evaluation (both Paper & ReChorus protocols) across 5-seed checkpoints."""
import csv
import os
import numpy as np
import pandas as pd
import torch
from scipy import stats

from _verify_protocol import load_or_build_corpus, build_model, all_scores, paper_protocol, rechorus_protocol

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDL_DIR = os.path.join(BASE, "model", "CleanExp", "main5")
DATA_DIR = os.path.join(BASE, "data")
OUT_CSV = os.path.join(BASE, "results_allrank_5seed.csv")

MODELS = [
    ("gformer", "GFormer", 1),
    ("simgcl", "SimGCL", 0),
    ("lightgcn", "LightGCN", 0),
    ("bprmf", "BPRMF", 0),
    ("directau", "DirectAU", 0),
]

DATASETS = [
    ("groc", "Grocery_and_Gourmet_Food"),
    ("ml1m", "ML_1MTOPK"),
]


class _Args:
    def __init__(self, path, dataset, emb_size=32, n_layers=2, share_pnn=0):
        self.path = path
        self.dataset = dataset
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.share_pnn = share_pnn


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    for tag, ds_name in DATASETS:
        corpus = load_or_build_corpus(DATA_DIR, ds_name)
        test_df = pd.read_csv(os.path.join(DATA_DIR, ds_name, "test.csv"), sep="\t")
        test_items = {}
        for u, i in zip(test_df.user_id, test_df.item_id):
            test_items.setdefault(int(u), []).append(int(i))
        train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}

        print(f"\n==================== {ds_name} (All-Rank 5 Seeds) ====================")
        by_model = {}
        for m_key, m_cls, spnn in MODELS:
            p_r20, p_n20, r_hr20, r_n20 = [], [], [], []
            for s in range(5):
                ckpt = os.path.join(MDL_DIR, f"main_{tag}_{m_key}_s{s}.pt")
                if not os.path.exists(ckpt):
                    continue
                cli = _Args(DATA_DIR, ds_name, emb_size=32, n_layers=2, share_pnn=spnn)
                model = build_model(m_cls, cli, corpus, device)
                model.load_state_dict(torch.load(ckpt, map_location=device))
                scores = all_scores(model, m_cls)

                pp, _ = paper_protocol(scores, test_items, train_items, [10, 20], start_id=1)
                rp = rechorus_protocol(scores, corpus, test_df, [10, 20])
                p_r20.append(pp["Recall@20"])
                p_n20.append(pp["NDCG@20"])
                r_hr20.append(rp["HR@20"])
                r_n20.append(rp["NDCG@20"])
                rows.append({
                    "dataset": ds_name, "model": m_cls, "seed": s,
                    "paper_Recall@10": f"{pp['Recall@10']:.4f}",
                    "paper_NDCG@10": f"{pp['NDCG@10']:.4f}",
                    "paper_Recall@20": f"{pp['Recall@20']:.4f}",
                    "paper_NDCG@20": f"{pp['NDCG@20']:.4f}",
                    "rechorus_HR@10": f"{rp['HR@10']:.4f}",
                    "rechorus_NDCG@10": f"{rp['NDCG@10']:.4f}",
                    "rechorus_HR@20": f"{rp['HR@20']:.4f}",
                    "rechorus_NDCG@20": f"{rp['NDCG@20']:.4f}",
                })
            if p_n20:
                by_model[m_cls] = {
                    "p_r20": np.array(p_r20), "p_n20": np.array(p_n20),
                    "r_hr20": np.array(r_hr20), "r_n20": np.array(r_n20),
                }
                print(f"  {m_cls:<10} | PAPER Recall@20={np.mean(p_r20):.4f}±{np.std(p_r20,ddof=1):.4f} "
                      f"NDCG@20={np.mean(p_n20):.4f}±{np.std(p_n20,ddof=1):.4f} | "
                      f"RECHORUS HR@20={np.mean(r_hr20):.4f}±{np.std(r_hr20,ddof=1):.4f} "
                      f"NDCG@20={np.mean(r_n20):.4f}±{np.std(r_n20,ddof=1):.4f}")

        if "GFormer" in by_model and len(by_model["GFormer"]["p_n20"]) >= 3:
            gf = by_model["GFormer"]
            for m_cls, d in by_model.items():
                if m_cls == "GFormer" or len(d["p_n20"]) != len(gf["p_n20"]):
                    continue
                _, p_pn = stats.ttest_rel(gf["p_n20"], d["p_n20"])
                _, p_rn = stats.ttest_rel(gf["r_n20"], d["r_n20"])
                print(f"    paired t-test GFormer vs {m_cls:<10}: "
                      f"Paper dNDCG@20={np.mean(gf['p_n20']-d['p_n20']):+.4f} (p={p_pn:.4f}) | "
                      f"ReChorus dNDCG@20={np.mean(gf['r_n20']-d['r_n20']):+.4f} (p={p_rn:.4f})")

    if rows:
        with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} all-rank rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()
