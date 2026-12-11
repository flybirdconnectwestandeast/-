# -*- coding: utf-8 -*-
"""Train the ReChorus GFormer port and evaluate it every N epochs under the
PAPER protocol (mask train only, all-rank, per-user Recall/NDCG), keeping the
best epoch -- i.e. an oracle-selection reproduction of the official Coach.run().

Usage (from ReChorus/src):
  python _oracle_eval.py --dataset lastfm --path ../data/ --epoch 100 --eval_every 3 \
      --b2 1e-6 [--seed 500]
"""
import os, sys, pickle, argparse, time
import numpy as np
import pandas as pd
import torch

from utils import utils
from helpers.BaseReader import BaseReader
from main import parse_global_args
from helpers.GFormerRunner import GFormerRunner
from helpers.BaseRunner import BaseRunner
import models.general as _gen
from models.general.GFormer import GFormer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', default='GFormer')
    ap.add_argument('--dataset', default='lastfm')
    ap.add_argument('--path', default='../data/')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--epoch', type=int, default=100)
    ap.add_argument('--eval_every', type=int, default=3)
    ap.add_argument('--seed', type=int, default=500)
    cli, _ = ap.parse_known_args()

    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = BaseReader.parse_data_args(p)
    p = BaseRunner.parse_runner_args(p)
    p = GFormer.parse_model_args(p)
    a, _ = p.parse_known_args(sys.argv[1:])   # keep --b2/--lr/... from the CLI
    a.dataset, a.path, a.random_seed = cli.dataset, cli.path, cli.seed
    a.test_all = 1                      # rank over all items at eval time
    a.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    a.model_path, a.log_file = '../model/GFormer/_oracle_tmp.pt', '../log/GFormer/_oracle_tmp.txt'
    utils.init_seed(a.random_seed)

    M = getattr(__import__('models.general.' + cli.model_name, fromlist=[cli.model_name]), cli.model_name)
    corpus = pickle.load(open(os.path.join(a.path, a.dataset, 'BaseReader.pkl'), 'rb'))
    model = M(a, corpus).to(a.device)
    runner = GFormerRunner(a)
    ds = {ph: M.Dataset(model, corpus, ph) for ph in ['train', 'dev', 'test']}
    for ph in ds:
        ds[ph].prepare()

    test_df = pd.read_csv(os.path.join(a.path, a.dataset, 'test.csv'), sep='\t')
    test_items = {}
    for u, i in zip(test_df.user_id, test_df.item_id):
        test_items.setdefault(int(u), []).append(int(i))
    train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}

    has_zero = (0 in train_items and len(train_items[0]) > 0) or any(0 in v for v in train_items.values())
    start_id = 0 if has_zero else 1

    def paper_metrics(Ks=(10, 20, 40)):
        model.eval()
        with torch.no_grad():
            emb = model._propagate(model.norm_adj)
            s = (emb[:model.user_num] @ emb[model.user_num:].t()).cpu().numpy()
        out = {}
        for k in Ks:
            recs, ndcgs = [], []
            for u, tst in test_items.items():
                sc = s[u].copy()
                if start_id == 1:
                    sc[0] = -np.inf
                if train_items.get(u):
                    sc[list(train_items[u])] = -np.inf
                top = np.argpartition(-sc, k - 1)[:k]
                top = top[np.argsort(-sc[top])]
                pos = {int(it): r for r, it in enumerate(top)}
                hits = [it for it in tst if int(it) in pos]
                recs.append(len(hits) / len(tst))
                maxdcg = np.sum([1.0 / np.log2(l + 2) for l in range(min(len(tst), k))])
                dcg = np.sum([1.0 / np.log2(pos[int(it)] + 2) for it in hits])
                ndcgs.append(dcg / maxdcg if maxdcg > 0 else 0.0)
            out['R@%d' % k] = float(np.mean(recs)); out['N@%d' % k] = float(np.mean(ndcgs))
        return out

    best = None
    t0 = time.time()
    for ep in range(1, cli.epoch + 1):
        loss = runner.fit(ds['train'], epoch=ep)
        if ep % cli.eval_every == 0 or ep == cli.epoch:
            m = paper_metrics()
            line = 'Epoch %3d loss=%.4f  ' % (ep, loss) + '  '.join('%s=%.4f' % kv for kv in m.items())
            if best is None or m['R@20'] > best[1]['R@20']:
                best = (ep, m)
                line += '  *'
            print(line, flush=True)
    print('\nBEST (oracle selection by R@20): epoch %d  ' % best[0] +
          '  '.join('%s=%.4f' % kv for kv in best[1].items()) +
          '   [%.0f s]' % (time.time() - t0))


if __name__ == '__main__':
    main()
