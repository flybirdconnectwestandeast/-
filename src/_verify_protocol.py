# -*- coding: utf-8 -*-
"""Independent verification harness for the ReChorus GFormer port.

Computes, from a saved checkpoint, both evaluation protocols:

  PAPER    : mask TRAIN only, rank over ALL items, per-user Recall@K / NDCG@K
             (identical to GFormer's Main.Coach.calcRes)
  RECHORUS : per-instance HR@K / NDCG@K with train+dev+test masked and the
             target re-injected in column 0 (identical to BaseRunner.predict +
             evaluate_method, for reproducing the logs)

Usage (from ReChorus/src):
  python _verify_protocol.py --model GFormer --dataset lastfm --path ../data/ \
      --ckpt ../model/GFormer/xxx.pt [--b2 1e-6 ...]
"""
import os, sys, pickle, argparse
import numpy as np
import pandas as pd
import torch
import scipy.sparse as sp


def build_model(kind, args, corpus):
    from models.general.GFormer import GFormer
    from models.general.LightGCN import LightGCN
    if kind == 'GFormer':
        return GFormer(args, corpus)
    return LightGCN(args, corpus)


def all_scores(model, kind):
    with torch.no_grad():
        if kind == 'GFormer':
            embeds = model._propagate(model.norm_adj)
            u_all, i_all = embeds[:model.user_num], embeds[model.user_num:]
        else:
            enc = model.encoder
            ego = torch.cat([enc.embedding_dict['user_emb'], enc.embedding_dict['item_emb']], 0)
            embs = [ego]
            for _ in range(len(enc.layers)):
                ego = torch.sparse.mm(enc.sparse_norm_adj, ego)
                embs.append(ego)
            all_e = torch.mean(torch.stack(embs, dim=1), dim=1)
            u_all, i_all = all_e[:enc.user_count], all_e[enc.user_count:]
        scores = (u_all @ i_all.t()).cpu().numpy()
    return scores


def paper_protocol(scores, test_items, train_items, Ks):
    """Mask train only; rank all items; per-user Recall/NDCG like the official code."""
    out = {}
    n_users = scores.shape[0]
    for k in Ks:
        recs, ndcgs = [], []
        for u in range(n_users):
            tst = test_items.get(u)
            if not tst:
                continue
            s = scores[u].copy()
            tr = train_items.get(u)
            if tr:
                s[list(tr)] = -np.inf
            top = np.argpartition(-s, k - 1)[:k]
            top = top[np.argsort(-s[top])]
            pos = {int(it): r for r, it in enumerate(top)}
            hits = [it for it in tst if int(it) in pos]
            recs.append(len(hits) / len(tst))
            max_dcg = np.sum([1.0 / np.log2(l + 2) for l in range(min(len(tst), k))])
            dcg = np.sum([1.0 / np.log2(pos[int(it)] + 2) for it in hits])
            ndcgs.append(dcg / max_dcg if max_dcg > 0 else 0.0)
        out['Recall@%d' % k] = float(np.mean(recs))
        out['NDCG@%d' % k] = float(np.mean(ndcgs))
    return out, len(recs)


def rechorus_protocol(scores, phases_df, corpus, test_df, Ks):
    """Reproduce BaseRunner.evaluate for the test phase (train+residual masked)."""
    n_items = corpus.n_items
    hrd, ndcgd = {k: [] for k in Ks}, {k: [] for k in Ks}
    # candidate column j -> item id j (column 0 = ground-truth slot)
    for u, tgt in zip(test_df.user_id.values, test_df.item_id.values):
        # candidate columns: 0 -> ground-truth slot, j (j>=1) -> item id j
        s = np.empty(n_items, dtype=np.float64)
        s[0] = scores[u, tgt]
        s[1:] = scores[u, 1:n_items]
        masked = list(corpus.train_clicked_set.get(u, set()) | corpus.residual_clicked_set.get(u, set()))
        s[masked] = -np.inf
        tgt_score = s[0]
        gt_rank = int((s >= tgt_score).sum())
        for k in Ks:
            hit = gt_rank <= k
            hrd[k].append(1.0 if hit else 0.0)
            ndcgd[k].append((1.0 / np.log2(gt_rank + 1)) if hit else 0.0)
    out = {}
    for k in Ks:
        out['HR@%d' % k] = float(np.mean(hrd[k]))
        out['NDCG@%d' % k] = float(np.mean(ndcgd[k]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='GFormer')
    ap.add_argument('--dataset', default='lastfm')
    ap.add_argument('--path', default='../data/')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--emb_size', type=int, default=32)
    ap.add_argument('--n_layers', type=int, default=2)
    args = ap.parse_args()

    from helpers.BaseReader import BaseReader
    from main import parse_global_args
    from models.general.GFormer import GFormer
    from models.general.LightGCN import LightGCN
    from helpers.GFormerRunner import GFormerRunner
    from helpers.BaseRunner import BaseRunner

    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = BaseReader.parse_data_args(p)
    p = BaseRunner.parse_runner_args(p)
    p = GFormer.parse_model_args(p)
    a = p.parse_args([])
    a.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    a.path, a.dataset, a.emb_size, a.n_layers = args.path, args.dataset, args.emb_size, args.n_layers
    a.model_path, a.log_file = '', ''

    corpus = pickle.load(open(os.path.join(a.path, a.dataset, 'BaseReader.pkl'), 'rb'))
    model = build_model(args.model, a, corpus).to(a.device)
    model.load_model(args.ckpt)
    model.eval()

    scores = all_scores(model, args.model)

    test_df = pd.read_csv(os.path.join(a.path, a.dataset, 'test.csv'), sep='\t')
    test_items = {}
    for u, i in zip(test_df.user_id, test_df.item_id):
        test_items.setdefault(int(u), []).append(int(i))
    train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}

    print('== %s | %s | %s' % (args.model, args.dataset, os.path.basename(args.ckpt)))
    pp, n_u = paper_protocol(scores, test_items, train_items, [10, 20, 40])
    print('  PAPER    (mask train, rank all, users=%d): ' % n_u +
          '  '.join('%s=%.4f' % (k, v) for k, v in pp.items()))
    rp = rechorus_protocol(scores, None, corpus, test_df, [5, 10, 20, 50])
    print('  RECHORUS (mask train+dev+test, instances=%d): ' % len(test_df) +
          '  '.join('%s=%.4f' % (k, v) for k, v in rp.items()))


if __name__ == '__main__':
    main()
