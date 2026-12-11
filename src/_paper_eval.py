# -*- coding: utf-8 -*-
"""Evaluate a trained ReChorus GFormer checkpoint under the PAPER's protocol.

Paper protocol (GFormer, SIGIR'23 / original Main.py):
  * mask ONLY training interactions
  * rank over ALL items
  * per-user Recall@K and NDCG@K, then average over users that have >=1 test item

Run from ReChorus/src so that the local packages import.
Usage:
  python _paper_eval.py --dataset lastfm --ckpt <path.pt> [--topk 20]
"""
import os, sys, pickle, argparse
import numpy as np
import pandas as pd
import torch

from utils import utils
from helpers.BaseReader import BaseReader
from helpers.GFormerRunner import GFormerRunner
from models.general.GFormer import GFormer
from main import parse_global_args


def build_args(argv):
    parser = argparse.ArgumentParser()
    parser = parse_global_args(parser)
    parser = GFormer.parse_model_args(parser)
    parser = GFormerRunner.parse_runner_args(parser)
    parser = BaseReader.parse_data_args(parser)
    parser.add_argument('--ckpt', type=str, required=True, help='checkpoint .pt path')
    return parser.parse_args(argv)


def per_user_metrics(scores, test_items, train_items, topk, start_id=1):
    """scores: [n_users, n_items]; test_items: dict u -> list; train_items: dict u -> set"""
    n_users = scores.shape[0]
    recalls, ndcgs = [], []
    for u in range(start_id, n_users):
        if u not in test_items:
            continue
        s = scores[u].copy()
        if start_id == 1:
            s[0] = -np.inf
        for i in train_items.get(u, ()):     # mask TRAIN ONLY (paper protocol)
            s[i] = -np.inf
        tst = test_items[u]
        # top-k by score
        k = min(topk, s.shape[0])
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        hit_pos = {int(it): r for r, it in enumerate(top)}
        hits = [it for it in tst if int(it) in hit_pos]
        recalls.append(len(hits) / len(tst))
        max_dcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(tst), topk)))
        dcg = sum(1.0 / np.log2(hit_pos[int(it)] + 2) for it in hits)
        ndcgs.append(dcg / max_dcg if max_dcg > 0 else 0.0)
    return float(np.mean(recalls)), float(np.mean(ndcgs)), len(recalls)


def main():
    args = build_args(sys.argv[1:])
    utils.init_seed(args.random_seed)
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    corpus_path = os.path.join(args.path, args.dataset, 'BaseReader.pkl')
    corpus = pickle.load(open(corpus_path, 'rb'))
    model = GFormer(args, corpus).to(args.device)
    model.load_model(args.ckpt)
    model.eval()

    with torch.no_grad():
        embeds = model._propagate(model.norm_adj)
        u_all, i_all = embeds[:model.user_num], embeds[model.user_num:]
        scores = (u_all @ i_all.t()).cpu().numpy()

    # test items from test.csv
    test_df = pd.read_csv(os.path.join(args.path, args.dataset, 'test.csv'), sep='\t')
    test_items = {}
    for u, i in zip(test_df.user_id, test_df.item_id):
        test_items.setdefault(int(u), []).append(int(i))

    # all known interactions (train) to mask
    train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}

    for k in [10, 20, 50]:
        r, n, nu = per_user_metrics(scores, test_items, train_items, k)
        print('PAPER-PROTOCOL  Recall@%-3d = %.4f   NDCG@%-3d = %.4f   (users=%d)'
              % (k, r, k, n, nu))


if __name__ == '__main__':
    main()
