# -*- coding: utf-8 -*-
"""Multi-seed rigorous validation of GFormerPlus (GFormer-DA) vs GFormer/LightGCN/SimGCL."""
import argparse
import csv
import os
import re
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify_protocol import load_or_build_corpus, paper_protocol, rechorus_protocol
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from main import parse_global_args
from models.general.GFormerPlus import GFormerPlus

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOG_DIR = os.path.join(BASE, 'log', 'GFormerDA')
MDL_DIR = os.path.join(BASE, 'model', 'GFormerDA')


def parse_metrics(logp):
    txt = open(logp, encoding='utf-8').read()
    m_test = re.findall(r'Test After Training:\s*\(([^)]+)\)', txt)
    m_best = re.findall(r'Best Iter\(dev\)=\s*(\d+)', txt)
    out = {'best_epoch': int(m_best[-1]) if m_best else -1}
    if m_test:
        for k in ['HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']:
            mm = re.search(k + r':([0-9.]+)', m_test[-1])
            out[k] = float(mm.group(1)) if mm else np.nan
    return out


def run_job(name, ds, bs, seed, test_all, extra):
    logp = os.path.join(LOG_DIR, f'{name}.txt')
    mdlp = os.path.join(MDL_DIR, f'{name}.pt')
    if os.path.exists(mdlp) and os.path.exists(logp):
        m = parse_metrics(logp)
        if not np.isnan(m.get('HR@20', np.nan)):
            print(f'[SKIP-DONE] {name} | ep={m["best_epoch"]} HR@20={m["HR@20"]:.4f} NDCG@20={m["NDCG@20"]:.4f}', flush=True)
            return m
    cmd = [
        PY, os.path.join(BASE, 'src', 'main.py'),
        '--model_name', 'GFormerPlus', '--dataset', ds, '--path', os.path.join(BASE, 'data') + os.sep,
        '--emb_size', '32', '--n_layers', '2', '--lr', '1e-3', '--l2', '0',
        '--batch_size', str(bs), '--eval_batch_size', '1024', '--num_neg', '1',
        '--test_all', str(test_all), '--random_seed', str(seed), '--main_metric', 'NDCG@20',
        '--topk', '5,10,20,50', '--gpu', '0',
        '--log_file', logp, '--model_path', mdlp,
    ] + extra
    print(f'[RUN] {name} ({ds}, seed={seed}, bs={bs}) ...', flush=True)
    r = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
    if r.returncode != 0:
        print(f'[ERR] {name} rc={r.returncode}\n{r.stderr[-600:]}', flush=True)
        return {}
    m = parse_metrics(logp)
    print(f'[DONE] {name} | ep={m.get("best_epoch")} HR@20={m.get("HR@20", float("nan")):.4f} NDCG@20={m.get("NDCG@20", float("nan")):.4f}', flush=True)
    return m


def eval_allrank_ckpt(mdlp, ds, sym_norm=1, decouple_dec=1, true_cir=1, rat_infer=0.0):
    device = torch.device('cuda')
    corpus = load_or_build_corpus(os.path.join(BASE, 'data'), ds)
    test_df = pd.read_csv(os.path.join(BASE, 'data', ds, 'test.csv'), sep='\t')
    test_items = {}
    for u, i in zip(test_df.user_id, test_df.item_id):
        test_items.setdefault(int(u), []).append(int(i))
    train_items = {u: set(v) for u, v in corpus.train_clicked_set.items()}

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
    a.sym_norm = sym_norm
    a.decouple_dec = decouple_dec
    a.true_cir = true_cir
    a.rat_infer = rat_infer
    a.model_path = ''
    a.log_file = ''
    m = GFormerPlus(a, corpus).to(device)
    m.load_state_dict(torch.load(mdlp, map_location=device))
    m.eval()
    with torch.no_grad():
        emb = m._propagate(m.norm_adj)
        scores = (emb[:m.user_num] @ emb[m.user_num:].t()).cpu().numpy()
        # Also measure train-test cosine similarity & gt/pnn norms
        m.pre_epoch()
        ego = m._ego_embeds()
        g1 = m.gcn_layers[0](m.norm_adj, ego)
        g2 = m.gcn_layers[1](m.norm_adj, g1)
        e3 = ego + g1 + g2
        pnn_out = m.pnn_layers[0](g2, m.anchorset_id, m.dists_tensor)
        gt_out, _ = m.gt_layer(m.all_one_adj, pnn_out)
        q_norm = float(m.gt_layer.qTrans.norm(2).item())
        pnn_norm = float(m.pnn_layers[0].linear_hidden.weight.norm(2).item())
    pp, _ = paper_protocol(scores, test_items, train_items, [20], start_id=1)
    rp = rechorus_protocol(scores, corpus, test_df, [20])
    return pp, rp, q_norm, pnn_norm


def analyze_rq6_plus(mdlp, ds):
    device = torch.device('cuda')
    corpus = load_or_build_corpus(os.path.join(BASE, 'data'), ds)
    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = BaseReader.parse_data_args(p); p = BaseRunner.parse_runner_args(p); p = GFormerPlus.parse_model_args(p)
    a, _ = p.parse_known_args([])
    a.device = device; a.path = os.path.join(BASE, 'data'); a.dataset = ds
    a.emb_size = 32; a.n_layers = 2; a.share_pnn = 1; a.sym_norm = 1; a.decouple_dec = 1; a.true_cir = 1
    a.model_path = ''; a.log_file = ''
    model = GFormerPlus(a, corpus).to(device)
    model.load_state_dict(torch.load(mdlp, map_location=device))
    model.eval()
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
    noise_df = pd.read_csv(os.path.join(BASE, 'data', ds, 'noisy_edges.csv'), sep='\t')
    noise_set = set(zip(noise_df.user_id.astype(int), noise_df.item_id.astype(int)))
    u_num = model.user_num
    ui_mask = (rows >= 1) & (rows < u_num) & (cols >= u_num + 1)
    df = pd.DataFrame({'u': rows[ui_mask], 'i': cols[ui_mask] - u_num, 'att': att_mean[ui_mask]})
    df['is_noise'] = [1 if (u, i) in noise_set else 0 for u, i in zip(df['u'], df['i'])]
    df['rel_att'] = df['att'] / np.maximum(df.groupby('u')['att'].transform('mean'), 1e-12)
    grp = df.groupby('u')['is_noise'].agg(['sum', 'count'])
    mixed = set(grp[(grp['sum'] >= 1) & (grp['sum'] < grp['count'])].index)
    sub = df[df['u'].isin(mixed)]
    tr = sub[sub['is_noise'] == 0]['rel_att'].values
    ns = sub[sub['is_noise'] == 1]['rel_att'].values
    _, p_mwu = stats.mannwhitneyu(tr, ns, alternative='greater')
    t_stat, _ = stats.ttest_ind(tr, ns, equal_var=False)
    print(f'[RQ6 {os.path.basename(mdlp)}] PNN_L2={model.pnn_layers[0].linear_hidden.weight.norm():.3f} '
          f'GT_q_L2={model.gt_layer.qTrans.norm():.3f} | True={tr.mean():.4f} vs Noise={ns.mean():.4f} '
          f'(gap={tr.mean()-ns.mean():+.4f}, t={t_stat:.2f}, p={p_mwu:.2e})', flush=True)


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MDL_DIR, exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else 'stage1'

    groc_da = ['--sym_norm', '1', '--decouple_dec', '1', '--mae_weight', '0.1', '--true_cir', '1',
               '--ssl_reg', '0.1', '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '1.0',
               '--ctra', '0.01', '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '15']
    ml1m_da = ['--sym_norm', '1', '--decouple_dec', '1', '--mae_weight', '0.1', '--true_cir', '1',
               '--ssl_reg', '0.02', '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '1.0',
               '--ctra', '0.01', '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '15']
    groc_sym_only = ['--sym_norm', '1', '--decouple_dec', '0', '--mae_weight', '0.0', '--true_cir', '0',
                     '--ssl_reg', '0.1', '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '1.0',
                     '--ctra', '1e-3', '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '15']
    ml1m_sym_only = ['--sym_norm', '1', '--decouple_dec', '0', '--mae_weight', '0.0', '--true_cir', '0',
                     '--ssl_reg', '0.02', '--keep_rate', '0.5', '--share_pnn', '1', '--b2', '1.0',
                     '--ctra', '1e-3', '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '15']

    if stage == 'stage1':
        # 1. Component isolation: sym_norm only (seed=0)
        run_job('groc_sym_only_s0', 'Grocery_and_Gourmet_Food', 4096, 0, 0, groc_sym_only)
        run_job('ml1m_sym_only_s0', 'ML_1MTOPK', 8192, 0, 0, ml1m_sym_only)

        # 2. Full GFormer-DA 3 seeds on Grocery & ML_1MTOPK
        groc_res, ml1m_res = [], []
        for s in [0, 1, 2]:
            groc_res.append(run_job(f'groc_da_s{s}', 'Grocery_and_Gourmet_Food', 4096, s, 0, groc_da))
        for s in [0, 1, 2]:
            ml1m_res.append(run_job(f'ml1m_da_s{s}', 'ML_1MTOPK', 8192, s, 0, ml1m_da))

        # 3. Noise20 + RQ6 check
        run_job('noise20_da_s0', 'Grocery_noise20', 4096, 0, 0, groc_da)

        # 4. All-Rank dual-protocol evaluations
        print('\n================ STAGE 1 SUMMARY ================', flush=True)
        for label, ds, names, sym, dec, cir in [
            ('Grocery sym_only', 'Grocery_and_Gourmet_Food', ['groc_sym_only_s0'], 1, 0, 0),
            ('Grocery GFormer-DA (3 seeds)', 'Grocery_and_Gourmet_Food', [f'groc_da_s{s}' for s in [0, 1, 2]], 1, 1, 1),
            ('ML_1M sym_only', 'ML_1MTOPK', ['ml1m_sym_only_s0'], 1, 0, 0),
            ('ML_1M GFormer-DA (3 seeds)', 'ML_1MTOPK', [f'ml1m_da_s{s}' for s in [0, 1, 2]], 1, 1, 1),
        ]:
            hrs, nds, pr20, pn20, rhr20, rn20 = [], [], [], [], [], []
            for nm in names:
                m = parse_metrics(os.path.join(LOG_DIR, f'{nm}.txt'))
                hrs.append(m['HR@20']); nds.append(m['NDCG@20'])
                pp, rp, qn, pn = eval_allrank_ckpt(os.path.join(MDL_DIR, f'{nm}.pt'), ds, sym, dec, cir, 0.0)
                pr20.append(pp['Recall@20']); pn20.append(pp['NDCG@20'])
                rhr20.append(rp['HR@20']); rn20.append(rp['NDCG@20'])
            print(f'{label:30s} | 100-way HR@20={np.mean(hrs):.4f}±{np.std(hrs,ddof=1) if len(hrs)>1 else 0:.4f} '
                  f'NDCG@20={np.mean(nds):.4f}±{np.std(nds,ddof=1) if len(nds)>1 else 0:.4f} | '
                  f'Paper AllRank R@20={np.mean(pr20):.4f} N@20={np.mean(pn20):.4f} | '
                  f'ReChorus AllRank HR@20={np.mean(rhr20):.4f} N@20={np.mean(rn20):.4f} | '
                  f'(GT_q={qn:.2f}, PNN={pn:.2f})', flush=True)

        # RQ6 & rat_infer test on noise20
        n20_pt = os.path.join(MDL_DIR, 'noise20_da_s0.pt')
        analyze_rq6_plus(n20_pt, 'Grocery_noise20')
        for eta in [0.0, 0.3, 0.5, 1.0]:
            pp, rp, _, _ = eval_allrank_ckpt(n20_pt, 'Grocery_noise20', 1, 1, 1, rat_infer=eta)
            print(f'  [noise20 rat_infer={eta:.1f}] Paper R@20={pp["Recall@20"]:.4f} N@20={pp["NDCG@20"]:.4f} '
                  f'| ReChorus HR@20={rp["HR@20"]:.4f} N@20={rp["NDCG@20"]:.4f}', flush=True)
        for eta in [0.0, 0.3, 0.5]:
            pp, rp, _, _ = eval_allrank_ckpt(os.path.join(MDL_DIR, 'groc_da_s0.pt'), 'Grocery_and_Gourmet_Food', 1, 1, 1, rat_infer=eta)
            print(f'  [groc_clean rat_infer={eta:.1f}] Paper R@20={pp["Recall@20"]:.4f} N@20={pp["NDCG@20"]:.4f} '
                  f'| ReChorus HR@20={rp["HR@20"]:.4f} N@20={rp["NDCG@20"]:.4f}', flush=True)

    elif stage == 'stage2':
        # Extreme sparsity sp80 (3 seeds) + lastfm (3 seeds)
        for s in [0, 1, 2]:
            run_job(f'sp80_da_s{s}', 'Grocery_sp80', 4096, s, 0, groc_da)
        lfm_da = ['--sym_norm', '1', '--decouple_dec', '1', '--mae_weight', '0.1', '--true_cir', '1',
                  '--ssl_reg', '0.1', '--keep_rate', '0.7', '--share_pnn', '1', '--b2', '1e-6',
                  '--ctra', '0.01', '--reg_weight', '1e-4', '--epoch', '120', '--early_stop', '20']
        for s in [0, 1, 500]:
            run_job(f'lfm_da_s{s}', 'lastfm', 4096, s, 1, lfm_da)
            pp, rp, qn, pn = eval_allrank_ckpt(os.path.join(MDL_DIR, f'lfm_da_s{s}.pt'), 'lastfm', 1, 1, 1, 0.0)
            print(f'  [lastfm s{s}] Paper R@20={pp["Recall@20"]:.4f} N@20={pp["NDCG@20"]:.4f} '
                  f'| ReChorus HR@20={rp["HR@20"]:.4f} N@20={rp["NDCG@20"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
