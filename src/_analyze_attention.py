# -*- coding: utf-8 -*-
"""RQ6 Rationale Discovery Diagnostic: True Edges vs. Injected Spurious Noise Edges.

Evaluates whether GFormer's topology-aware Graph Transformer assigns higher rationale
attention scores to genuine user-item interactions than to injected noise edges on
Grocery_noise20, comparing:
  1) Legacy port (reg_mode='all', pnn_init='chorus', where sampler.pnn collapses to 0)
  2) Repaired port (reg_mode='model', pnn_init='official')
  3) Task-adaptive shared PNN (reg_mode='model', pnn_init='official', share_pnn=1)
"""
import argparse
import os
import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats


def analyze_checkpoint(ckpt_path, dataset, path, emb_size=32, n_layers=2,
                       reg_mode='model', pnn_init='official', share_pnn=0):
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner
    from main import parse_global_args
    from models.general.GFormer import GFormer

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    corpus = pickle.load(open(os.path.join(path, dataset, 'BaseReader.pkl'), 'rb'))

    p = argparse.ArgumentParser()
    p = parse_global_args(p)
    p = BaseReader.parse_data_args(p)
    p = BaseRunner.parse_runner_args(p)
    p = GFormer.parse_model_args(p)
    a = p.parse_args([])
    a.device = device
    a.path, a.dataset = path, dataset
    a.emb_size, a.n_layers = emb_size, n_layers
    a.reg_mode, a.pnn_init, a.share_pnn = reg_mode, pnn_init, share_pnn
    a.model_path, a.log_file = '', ''

    model = GFormer(a, corpus).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Check PNN weight norm to verify collapse vs active projection
    pnn_mod = model.pnn_layers[0] if share_pnn else model.sampler.pnn
    pnn_norm = float(pnn_mod.linear_hidden.weight.norm(2).item())

    # Average rationale scores across 5 random anchor draws to reduce single-draw variance
    rng_state = np.random.get_state()
    np.random.seed(42)
    att_accum = None
    rows = cols = None
    for _ in range(5):
        model.pre_epoch()
        r, c, att = model.get_edge_attention()
        if att_accum is None:
            rows, cols, att_accum = r, c, att.astype(np.float64)
        else:
            att_accum += att.astype(np.float64)
    np.random.set_state(rng_state)
    att_mean = att_accum / 5.0

    noise_df = pd.read_csv(os.path.join(path, dataset, 'noisy_edges.csv'), sep='\t')
    noise_set = set(zip(noise_df.user_id.astype(int), noise_df.item_id.astype(int)))

    # Filter user -> item edges (row < user_num and col >= user_num)
    u_num = model.user_num
    ui_mask = (rows >= 1) & (rows < u_num) & (cols >= u_num + 1)
    u_ids = rows[ui_mask]
    i_ids = cols[ui_mask] - u_num
    ui_att = att_mean[ui_mask]

    # Within-user normalized score: att(u, i) / mean_{j in N(u)} att(u, j)
    # Eliminates trivial 1/deg(u) degree confounding!
    df = pd.DataFrame({'u': u_ids, 'i': i_ids, 'att': ui_att})
    df['is_noise'] = [1 if (u, i) in noise_set else 0 for u, i in zip(df['u'], df['i'])]
    user_means = df.groupby('u')['att'].transform('mean')
    df['rel_att'] = df['att'] / np.maximum(user_means, 1e-12)

    # Restrict to users that have both >=1 true edge and >=1 noise edge for fair within-user comparison
    grp = df.groupby('u')['is_noise'].agg(['sum', 'count'])
    mixed_users = set(grp[(grp['sum'] >= 1) & (grp['sum'] < grp['count'])].index)
    sub = df[df['u'].isin(mixed_users)]

    true_rel = sub[sub['is_noise'] == 0]['rel_att'].values
    noise_rel = sub[sub['is_noise'] == 1]['rel_att'].values

    stat_u, p_mwu = stats.mannwhitneyu(true_rel, noise_rel, alternative='greater')
    t_stat, p_welch = stats.ttest_ind(true_rel, noise_rel, equal_var=False)

    return {
        'ckpt': os.path.basename(ckpt_path),
        'pnn_weight_l2': pnn_norm,
        'n_mixed_users': len(mixed_users),
        'n_true_edges': len(true_rel),
        'n_noise_edges': len(noise_rel),
        'true_rel_mean': float(np.mean(true_rel)),
        'noise_rel_mean': float(np.mean(noise_rel)),
        'rel_gap': float(np.mean(true_rel) - np.mean(noise_rel)),
        'true_rel_std': float(np.std(true_rel)),
        'noise_rel_std': float(np.std(noise_rel)),
        't_stat': float(t_stat),
        'p_welch': float(p_welch),
        'p_mwu': float(p_mwu),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='Grocery_noise20')
    ap.add_argument('--path', default='../data/')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--reg_mode', default='model')
    ap.add_argument('--pnn_init', default='official')
    ap.add_argument('--share_pnn', type=int, default=0)
    args = ap.parse_args()

    res = analyze_checkpoint(
        args.ckpt, args.dataset, args.path,
        reg_mode=args.reg_mode, pnn_init=args.pnn_init, share_pnn=args.share_pnn
    )
    print('== Rationale Attention Diagnostic (%s | %s) ==' % (args.dataset, res['ckpt']))
    print('  sampler PNN weight L2 norm : %.6f' % res['pnn_weight_l2'])
    print('  mixed users=%d (true edges=%d, noise edges=%d)' % (
        res['n_mixed_users'], res['n_true_edges'], res['n_noise_edges']))
    print('  within-user relative att   : True=%.4f (±%.4f) vs Noise=%.4f (±%.4f) | gap=%+.4f' % (
        res['true_rel_mean'], res['true_rel_std'], res['noise_rel_mean'], res['noise_rel_std'], res['rel_gap']))
    print('  Welch t=%.3f (p=%.3e) | Mann-Whitney U p=%.3e' % (
        res['t_stat'], res['p_welch'], res['p_mwu']))


if __name__ == '__main__':
    main()
