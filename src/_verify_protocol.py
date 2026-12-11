# -*- coding: utf-8 -*-
"""Independent dual-protocol verification harness for ReChorus models.

Computes, from a saved checkpoint, both evaluation protocols:
  PAPER    : mask TRAIN only (+ reserved padding item 0 on 1-indexed datasets),
             rank over ALL real items, per-user Recall@K / NDCG@K
  RECHORUS : per-instance HR@K / NDCG@K with train+dev+test masked and the
             target re-injected in column 0 (identical to BaseRunner.predict)
"""
import argparse
import importlib
import os
import pickle
import numpy as np
import pandas as pd
import torch


def load_or_build_corpus(path, dataset):
    from helpers.BaseReader import BaseReader
    pkl_path = os.path.join(path, dataset, 'BaseReader.pkl')
    if os.path.exists(pkl_path):
        return pickle.load(open(pkl_path, 'rb'))
    ns = argparse.Namespace(path=path, dataset=dataset, sep='\t')
    corpus = BaseReader(ns)
    pickle.dump(corpus, open(pkl_path, 'wb'))
    return corpus


def build_model(kind, cli_args, corpus, device):
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner
    from main import parse_global_args

    mod = importlib.import_module(f'models.general.{kind}')
    cls = getattr(mod, kind)

    p = argparse.ArgumentParser()
    p = parse_global_args(p)
    p = BaseReader.parse_data_args(p)
    p = BaseRunner.parse_runner_args(p)
    p = cls.parse_model_args(p)
    a, _ = p.parse_known_args([])
    a.device = device
    a.path = cli_args.path
    a.dataset = cli_args.dataset
    a.emb_size = cli_args.emb_size
    if hasattr(a, 'n_layers'):
        a.n_layers = cli_args.n_layers
    if hasattr(a, 'share_pnn'):
        a.share_pnn = cli_args.share_pnn
    a.model_path, a.log_file = '', ''
    return cls(a, corpus).to(device)


@torch.no_grad()
def all_scores(model, kind):
    model.eval()
    if hasattr(model, '_propagate') and kind.startswith('GFormer'):
        embeds = model._propagate(model.norm_adj)
        u_all, i_all = embeds[:model.user_num], embeds[model.user_num:]
    elif kind == 'SimGCL':
        u_all, i_all = model._propagate(perturbed=False)
    elif kind == 'LightGCN':
        u_all, i_all = model.encoder.propagate_all()
    elif hasattr(model, 'u_embeddings') and hasattr(model, 'i_embeddings'):
        u_all = model.u_embeddings.weight if isinstance(model.u_embeddings, torch.nn.Embedding) else model.u_embeddings
        i_all = model.i_embeddings.weight if isinstance(model.i_embeddings, torch.nn.Embedding) else model.i_embeddings
    else:
        raise ValueError(f'Unsupported model kind for full-matrix scoring: {kind}')
    return (u_all @ i_all.t()).cpu().numpy()


def paper_protocol(scores, test_items, train_items, Ks, start_id=1):
    """Mask train (+ padding slot 0 if 1-indexed); rank all real items; per-user Recall/NDCG."""
    out = {}
    n_users = scores.shape[0]
    for k in Ks:
        recs, ndcgs = [], []
        for u in range(start_id, n_users):
            tst = test_items.get(u)
            if not tst:
                continue
            s = scores[u].copy()
            if start_id == 1:
                s[0] = -np.inf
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


def rechorus_protocol(scores, corpus, test_df, Ks):
    """Reproduce BaseRunner.evaluate with test_all=1 (1-indexed safe)."""
    n_items = corpus.n_items
    hrd, ndcgd = {k: [] for k in Ks}, {k: [] for k in Ks}
    for u, tgt in zip(test_df.user_id.values, test_df.item_id.values):
        u, tgt = int(u), int(tgt)
        s = np.empty(n_items, dtype=np.float64)
        s[0] = scores[u, tgt]
        s[1:] = scores[u, 1:n_items]
        masked = [it for it in (corpus.train_clicked_set.get(u, set()) | corpus.residual_clicked_set.get(u, set())) if it >= 1]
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
    ap.add_argument('--emb_size', type=int, default=32)
    ap.add_argument('--n_layers', type=int, default=2)
    ap.add_argument('--share_pnn', type=int, default=0)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    corpus = load_or_build_corpus(args.path, args.dataset)
    model = build_model(args.model, args, corpus, device)
    model.load_model(args.ckpt)
    model.eval()

    scores = all_scores(model, args.model)

    test_df = pd.read_csv(os.path.join(args.path, args.dataset, 'test.csv'), sep='\t')
    test_items = {}
    for u, i in zip(test_df.user_id, test_df.item_id):
        test_items.setdefault(int(u), []).append(int(i))
    train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}
    has_zero = (0 in train_items and len(train_items[0]) > 0) or any(0 in v for v in train_items.values())
    start_id = 0 if has_zero else 1

    print('== %s | %s | %s' % (args.model, args.dataset, os.path.basename(args.ckpt)))
    pp, n_u = paper_protocol(scores, test_items, train_items, [10, 20, 40], start_id=start_id)
    print('  PAPER    (mask train, rank all, users=%d): ' % n_u +
          '  '.join('%s=%.4f' % (k, v) for k, v in pp.items()))
    rp = rechorus_protocol(scores, corpus, test_df, [5, 10, 20, 50])
    print('  RECHORUS (mask train+dev+test, instances=%d): ' % len(test_df) +
          '  '.join('%s=%.4f' % (k, v) for k, v in rp.items()))


if __name__ == '__main__':
    main()
