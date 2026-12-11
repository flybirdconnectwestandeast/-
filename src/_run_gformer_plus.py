# -*- coding: utf-8 -*-
"""Controlled probe & All-Rank validation for GFormerPlus innovations."""
import argparse
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify_protocol import load_or_build_corpus, paper_protocol, rechorus_protocol
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from main import parse_global_args
from models.general.GFormerPlus import GFormerPlus

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

JOBS = [
    ('groc_dec_only', 'Grocery_and_Gourmet_Food', '4096',
     ['--decouple_dec', '1', '--cos_ssm', '0', '--mae_weight', '0.1', '--ssl_reg', '0.1',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '1.0', '--ctra', '1e-3',
      '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '15']),
    ('groc_cos_coupled', 'Grocery_and_Gourmet_Food', '4096',
     ['--decouple_dec', '0', '--cos_ssm', '1', '--tau', '0.15', '--mae_weight', '0.0', '--ssl_reg', '0.0',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '0.5', '--ctra', '0.05',
      '--reg_weight', '1e-5', '--epoch', '120', '--early_stop', '15']),
    ('groc_plus_t015', 'Grocery_and_Gourmet_Food', '4096',
     ['--decouple_dec', '1', '--cos_ssm', '1', '--tau', '0.15', '--mae_weight', '0.2', '--ssl_reg', '0.0',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '0.5', '--ctra', '0.05',
      '--reg_weight', '1e-5', '--epoch', '120', '--early_stop', '15']),
    ('groc_plus_t020', 'Grocery_and_Gourmet_Food', '4096',
     ['--decouple_dec', '1', '--cos_ssm', '1', '--tau', '0.20', '--mae_weight', '0.2', '--ssl_reg', '0.0',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '0.5', '--ctra', '0.05',
      '--reg_weight', '1e-5', '--epoch', '120', '--early_stop', '15']),
    ('ml1m_dec_only', 'ML_1MTOPK', '8192',
     ['--decouple_dec', '1', '--cos_ssm', '0', '--mae_weight', '0.1', '--ssl_reg', '0.02',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '1.0', '--ctra', '1e-3',
      '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '15']),
    ('ml1m_plus_t015', 'ML_1MTOPK', '8192',
     ['--decouple_dec', '1', '--cos_ssm', '1', '--tau', '0.15', '--mae_weight', '0.2', '--ssl_reg', '0.0',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '0.5', '--ctra', '0.05',
      '--reg_weight', '1e-5', '--epoch', '120', '--early_stop', '15']),
    ('ml1m_plus_t020', 'ML_1MTOPK', '8192',
     ['--decouple_dec', '1', '--cos_ssm', '1', '--tau', '0.20', '--mae_weight', '0.2', '--ssl_reg', '0.0',
      '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '0.5', '--ctra', '0.05',
      '--reg_weight', '1e-5', '--epoch', '120', '--early_stop', '15']),
]


def main():
    os.makedirs(os.path.join(BASE, 'log', 'PlusProbe'), exist_ok=True)
    os.makedirs(os.path.join(BASE, 'model', 'PlusProbe'), exist_ok=True)

    for name, ds, bs, extra in JOBS:
        logp = os.path.join(BASE, 'log', 'PlusProbe', f'{name}_bs{bs}.txt')
        mdlp = os.path.join(BASE, 'model', 'PlusProbe', f'{name}_bs{bs}.pt')
        cmd = [
            PY, os.path.join(BASE, 'src', 'main.py'),
            '--model_name', 'GFormerPlus', '--dataset', ds, '--path', os.path.join(BASE, 'data') + os.sep,
            '--emb_size', '32', '--n_layers', '2', '--lr', '1e-3', '--l2', '0',
            '--batch_size', bs, '--eval_batch_size', '1024', '--num_neg', '1',
            '--test_all', '0', '--random_seed', '0', '--main_metric', 'NDCG@20',
            '--topk', '5,10,20,50', '--gpu', '0',
            '--log_file', logp, '--model_path', mdlp,
        ] + extra
        print(f'=== Running {name} (bs={bs}) ===', flush=True)
        r = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
        lines = []
        if os.path.exists(logp):
            lines = [l for l in open(logp, encoding='utf-8').read().splitlines()
                     if 'Test After Training' in l or 'Best Iter' in l]
        print(f'{name} rc={r.returncode} | ' + ' || '.join(lines[-2:]), flush=True)

    # All-Rank dual-protocol eval + zero-shot rat_infer=0.5 check
    device = torch.device('cuda')
    for ds in ['Grocery_and_Gourmet_Food', 'ML_1MTOPK']:
        corpus = load_or_build_corpus(os.path.join(BASE, 'data'), ds)
        test_df = pd.read_csv(os.path.join(BASE, 'data', ds, 'test.csv'), sep='\t')
        test_items = {}
        for u, i in zip(test_df.user_id, test_df.item_id):
            test_items.setdefault(int(u), []).append(int(i))
        train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}
        print(f'\n=== All-Rank Dual-Protocol Eval: {ds} ===', flush=True)
        for name, jds, bs, extra in JOBS:
            if jds != ds:
                continue
            mdlp = os.path.join(BASE, 'model', 'PlusProbe', f'{name}_bs{bs}.pt')
            if not os.path.exists(mdlp):
                continue
            cos_ssm = int(extra[extra.index('--cos_ssm') + 1])
            dec = int(extra[extra.index('--decouple_dec') + 1])
            for rat in [0.0, 0.5]:
                p = argparse.ArgumentParser()
                p = parse_global_args(p)
                p = BaseReader.parse_data_args(p)
                p = BaseRunner.parse_runner_args(p)
                p = GFormerPlus.parse_model_args(p)
                a, _ = p.parse_known_args([])
                a.device = device
                a.path = os.path.join(BASE, 'data')
                a.dataset = ds
                a.emb_size = 32
                a.n_layers = 2
                a.share_pnn = 1
                a.decouple_dec = dec
                a.cos_ssm = cos_ssm
                a.rat_infer = rat
                a.model_path = ''
                a.log_file = ''
                m = GFormerPlus(a, corpus).to(device)
                m.load_state_dict(torch.load(mdlp, map_location=device))
                m.eval()
                with torch.no_grad():
                    emb = m._propagate(m.norm_adj)
                    scores = (emb[:m.user_num] @ emb[m.user_num:].t()).cpu().numpy()
                pp, _ = paper_protocol(scores, test_items, train_items, [20], start_id=1)
                rp = rechorus_protocol(scores, corpus, test_df, [20])
                print(
                    f"  {name:18s} rat={rat} | Paper R@20={pp['Recall@20']:.4f} N@20={pp['NDCG@20']:.4f} "
                    f"| ReChorus HR@20={rp['HR@20']:.4f} N@20={rp['NDCG@20']:.4f}",
                    flush=True,
                )


if __name__ == '__main__':
    main()
