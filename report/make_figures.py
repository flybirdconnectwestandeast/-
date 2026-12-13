# -*- coding: utf-8 -*-
"""Generate 9 clean, publication-grade figures (including theoretical innovation
architecture diagram, representation-drift diagnosis, and full empirical results)."""
import csv
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'figs')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(BASE, 'src'))

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9

BLUE = '#3B75AF'
ORANGE = '#EF8636'
GREEN = '#519E3E'
RED = '#C53A32'
PURPLE = '#8D6BB8'
TEAL = '#4FA7A6'
BROWN = '#8C564B'
SLATE = '#6E7B8B'


def parse_metric_str(m_str: str):
    out = {}
    for part in (m_str or '').split(','):
        if ':' in part:
            k, v = part.strip().split(':', 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


def load_clean_groups():
    rows = list(csv.DictReader(open(os.path.join(BASE, 'results_clean.csv'), encoding='utf-8-sig')))
    groups = {}
    for r in rows:
        grp = re.sub(r'_s\d+\.txt$', '', r['log'])
        tst = parse_metric_str(r['test'])
        dev = parse_metric_str(r['dev'])
        groups.setdefault(grp, []).append({
            'seed': int(r['seed']) if r.get('seed') else 0,
            'test': tst,
            'dev': dev,
            'best_ep': int(r['best_epoch']) if r.get('best_epoch') else 0,
        })
    stats = {}
    for grp, lst in groups.items():
        hr20 = np.array([x['test'].get('HR@20', np.nan) for x in lst])
        nd20 = np.array([x['test'].get('NDCG@20', np.nan) for x in lst])
        d_nd20 = np.array([x['dev'].get('NDCG@20', np.nan) for x in lst])
        stats[grp] = {
            'n': len(lst),
            'hr_m': float(np.mean(hr20)), 'hr_s': float(np.std(hr20, ddof=1)) if len(hr20) > 1 else 0.0,
            'nd_m': float(np.mean(nd20)), 'nd_s': float(np.std(nd20, ddof=1)) if len(nd20) > 1 else 0.0,
            'dev_nd_m': float(np.mean(d_nd20)),
        }
    return stats


def load_da_stats():
    da_dir = os.path.join(BASE, 'log', 'GFormerDA')
    out = {}
    for key, seeds in [('groc_da', [0, 1, 2, 3, 4]), ('ml1m_da', [0, 1, 2, 3, 4]), ('lfm_da', [0, 1, 500])]:
        hrs, nds = [], []
        for s in seeds:
            p = os.path.join(da_dir, f'{key}_s{s}.txt')
            if not os.path.exists(p):
                continue
            txt = open(p, encoding='utf-8', errors='ignore').read()
            mt = re.findall(r'Test After Training:\s*\(([^)]+)\)', txt)
            if mt:
                d = parse_metric_str(mt[-1])
                hrs.append(d['HR@20']); nds.append(d['NDCG@20'])
        out[key] = {
            'hr_m': float(np.mean(hrs)), 'hr_s': float(np.std(hrs, ddof=1)) if len(hrs) > 1 else 0.0,
            'nd_m': float(np.mean(nds)), 'nd_s': float(np.std(nds, ddof=1)) if len(nds) > 1 else 0.0,
        }
    return out


def _box(ax, x, y, w, h, text, fc='#F4F6F9', ec='#444', tc='#111', fs=7.8, bold=False, ls='-'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.02',
                       facecolor=fc, edgecolor=ec, linewidth=1.1, linestyle=ls)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
            color=tc, fontweight='bold' if bold else 'normal', linespacing=1.28)


def _arrow(ax, x1, y1, x2, y2, col='#333', lw=1.2, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw, ls=ls, shrinkA=1, shrinkB=1))


def fig1_innovation_architecture():
    """Theoretical innovation schematic: Coupled GFormer vs Decoupled & Aligned GFormer-DA."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.25))
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    # --- Left Panel: Original Coupled GFormer ---
    ax = axes[0]
    ax.text(0.5, 0.97, '(a) 原版 GFormer：耦合编码—解码架构（存在表征偏移）',
            ha='center', va='top', fontsize=9.2, fontweight='bold', color='#222')

    _box(ax, 0.02, 0.72, 0.30, 0.16, '掩码编码器\nE_enc = ego + 2×GCN\n(5种子范数 0.69~0.96)', fc='#EBF3FA', ec=BLUE, fs=6.6)
    _box(ax, 0.02, 0.44, 0.30, 0.19, '掩码解码分支\nPNN + GT(decoder_adj)\n(范数达骨架 1.16~2.55×)', fc='#FDECEC', ec=RED, tc='#900', fs=6.5, bold=True)
    _box(ax, 0.39, 0.58, 0.27, 0.17, '耦合求和表示\nE_train = E_enc + E_dec\n(梯度被解码器主导)', fc='#FFF3E0', ec=ORANGE, fs=6.6, bold=True)
    _box(ax, 0.73, 0.60, 0.25, 0.14, '主推荐损失 L_Rec\n(隐式承担重构)', fc='#FFF8EE', ec=ORANGE, fs=6.8)

    _box(ax, 0.02, 0.19, 0.30, 0.16, '推理路径 (Eval)\n仅保留 E_test = E_enc\n(直接丢弃 PNN+GT)', fc='#F0F4F8', ec=SLATE, fs=6.6, ls='--')
    _box(ax, 0.39, 0.19, 0.59, 0.16, '训练—推理表征严重偏移 (5 种子实测)\ncos(E_train, E_test) = 0.724 (Grocery) / 0.066 (ML_1M)', fc='#FCE4E4', ec=RED, tc=RED, fs=6.4, bold=True)

    _box(ax, 0.02, 0.02, 0.96, 0.11, '原补集独立项 L_CIR：未归一化逐维 logsumexp(e_R * e_C)  →  存在嵌入模长缩零退化解',
         fc='#F5F0FA', ec=PURPLE, tc='#4A2C6B', fs=6.6)

    _arrow(ax, 0.335, 0.80, 0.38, 0.71, BLUE, 1.3)
    _arrow(ax, 0.335, 0.53, 0.38, 0.62, RED, 1.6)
    _arrow(ax, 0.675, 0.67, 0.72, 0.67, ORANGE, 1.3)
    _arrow(ax, 0.525, 0.565, 0.525, 0.365, RED, 1.3, '--')
    _arrow(ax, 0.335, 0.27, 0.38, 0.27, SLATE, 1.2, '--')

    # --- Right Panel: Our Proposed GFormer-DA ---
    ax = axes[1]
    ax.text(0.5, 0.97, '(b) 本文改进 GFormer-DA：解耦对齐与辅助超球面正则',
            ha='center', va='top', fontsize=9.2, fontweight='bold', color=RED)

    _box(ax, 0.02, 0.72, 0.31, 0.16, '干净编码主干 E_enc\nego + 2×GCN(encoder)\n(cos 恢复至 0.981 / 0.996)', fc='#E8F5E9', ec=GREEN, tc='#1B5E20', fs=6.5, bold=True)
    _box(ax, 0.40, 0.73, 0.25, 0.14, '主推荐目标 L_Rec\n保留模长流行度先验\n(消除早停崩溃)', fc='#E8F5E9', ec=GREEN, tc='#1B5E20', fs=6.6, bold=True)
    _box(ax, 0.72, 0.73, 0.26, 0.14, '对称拉普拉斯推理\nD^(-1/2) A D^(-1/2)\n(训练—推理一致)', fc='#E3F2FD', ec=BLUE, tc='#0D47A1', fs=6.6, bold=True)

    _box(ax, 0.02, 0.44, 0.31, 0.18, '核心改进：独立 MAE 解码器\nE_dec = PNN + GT(dec)\n(不加回主推荐表征)', fc='#FFF3E0', ec=ORANGE, tc='#8A4200', fs=6.5, bold=True)
    _box(ax, 0.40, 0.45, 0.58, 0.16, '显式点积重构损失 λ_mae · L_MAE(E_dec)\n向 PNN / GT 回传纯粹重构梯度\n保持强去噪注意力判别力 (p = 5.7e-70)', fc='#FFF8EE', ec=ORANGE, fs=6.5)

    _box(ax, 0.02, 0.20, 0.31, 0.16, '协同理性/补集双视图\nG_R (高理性) vs G_C\n理性监督损失 L_RD', fc='#EBF3FA', ec=TEAL, fs=6.6)
    _box(ax, 0.40, 0.20, 0.58, 0.16, '解耦后辅助正则：尺度不变余弦 L_CIR (式 15)\nL_CIR = log mean exp( cos(e_k^R, e_k^C) / τ_cl )\n解耦后协同提升 100 路精度并加速收敛', fc='#F3E8FF', ec=PURPLE, tc='#4A148C', fs=6.5, bold=True)

    _box(ax, 0.02, 0.02, 0.96, 0.11, '适用边界实测：常规/稠密/含噪场景解耦占优；极端破碎图 sp80 (均度 1.6) 需全局锚点桥接',
         fc='#FCE4E4', ec=RED, tc='#7F1D1D', fs=6.5, bold=True)

    _arrow(ax, 0.345, 0.80, 0.39, 0.80, GREEN, 1.5)
    _arrow(ax, 0.665, 0.80, 0.71, 0.80, BLUE, 1.4, '--')
    _arrow(ax, 0.175, 0.705, 0.175, 0.635, ORANGE, 1.3)
    _arrow(ax, 0.345, 0.53, 0.39, 0.53, ORANGE, 1.4)
    _arrow(ax, 0.345, 0.28, 0.39, 0.28, PURPLE, 1.4)

    fig.suptitle('图 8  改进架构对比：原版 GFormer 耦合编解码 vs 本文解耦对齐架构 GFormer-DA', fontsize=10.4, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, 'fig1_gformer_da_arch.png'), dpi=230)
    plt.close(fig)


def fig2_diagnosis_hypotheses():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.55))
    ax = axes[0]
    comps = ['ego\n(推理保留)', 'GCN-1\n(推理保留)', 'GCN-2\n(推理保留)', 'PNN\n(推理丢弃)', 'GT_dec\n(推理丢弃)']
    groc_n = [0.3893, 0.3108, 0.2800, 0.6484, 0.7168]
    ml1m_n = [0.3137, 0.2252, 0.2107, 0.7965, 1.6976]
    x = np.arange(len(comps)); w = 0.36
    b1 = ax.bar(x - w/2, groc_n, w, color=ORANGE, edgecolor='#333', lw=0.4, label='Grocery (cos: 0.724→0.981)')
    b2 = ax.bar(x + w/2, ml1m_n, w, color=BLUE, edgecolor='#333', lw=0.4, label='ML_1M (cos: 0.066→0.996)')
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f'{r.get_height():.2f}', (r.get_x() + r.get_width()/2, r.get_height() + 0.03),
                        ha='center', va='bottom', fontsize=7.0, fontweight='bold')
    ax.axvline(2.5, ls='--', color=RED, lw=1.0)
    ax.text(1.0, 1.08, '推理保留骨架\n(单层范数 0.21~0.39)', ha='center', fontsize=7.2, color='#333',
            bbox=dict(boxstyle='round,pad=0.22', fc='#F5F7FA', ec='#BBB', lw=0.6))
    ax.text(3.38, 1.38, '丢弃解码分支主导训练\n(dec/enc 比达 2.55×!)', ha='center', fontsize=7.1, color=RED, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.22', fc='#FFF0F0', ec=RED, lw=0.7))
    ax.set_xticks(x); ax.set_xticklabels(comps, fontsize=7.6)
    ax.set_ylim(0, 2.08)
    ax.set_ylabel('5 种子平均节点表示 L2 范数')
    ax.set_title('(a) 5 种子实测：耦合解码分支范数主导与表征偏移', fontsize=9.1, fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=7.3, frameon=False, loc='upper left')

    ax = axes[1]
    exps = ['原GFormer\n(耦合)', '+仅对称\n(未解耦)', '+仅余弦CIR\n(未解耦)', 'Cosine-SSM\n(超球面反例)', '+仅解耦\n(核心改进)', 'GFormer-DA\n(完整改进)']
    ar_r20 = [0.0594, 0.0585, 0.0599, 0.0644, 0.0689, 0.0681]
    ar_nd = [0.0239, 0.0249, 0.0257, 0.0276, 0.0291, 0.0288]
    cols = [ORANGE, SLATE, TEAL, PURPLE, GREEN, RED]
    x2 = np.arange(len(exps)); w2 = 0.36
    b1 = ax.bar(x2 - w2/2, ar_r20, w2, color=cols, edgecolor='#333', lw=0.4)
    b2 = ax.bar(x2 + w2/2, ar_nd, w2, color=cols, alpha=0.45, hatch='//', edgecolor='#333', lw=0.4)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f'{r.get_height():.4f}', (r.get_x() + r.get_width()/2, r.get_height() + 0.0012),
                        ha='center', va='bottom', fontsize=6.2, rotation=90)
    ax.set_xticks(x2); ax.set_xticklabels(exps, fontsize=7.0)
    ax.set_ylim(0, 0.095)
    ax.set_ylabel('Grocery 论文口径全库指标')
    ax.set_title('(b) 2×2 组件隔离与竞争假设反例验证（Grocery）', fontsize=9.1, fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=SLATE, edgecolor='#333', label='Paper Recall@20'),
                       Patch(facecolor=SLATE, alpha=0.45, hatch='//', edgecolor='#333', label='Paper NDCG@20')],
              fontsize=7.3, frameon=False, loc='upper left', ncol=2)

    fig.suptitle('图 9  5 种子表征偏移定量诊断与 2×2 组件隔离验证', fontsize=10.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig2_diagnosis_hypotheses.png'), dpi=220)
    plt.close(fig)


def fig3_main(stats, da_stats):
    models = [
        ('GFormer-DA', 'da', RED),
        ('GFormer', 'gformer', ORANGE),
        ('SimGCL', 'simgcl', TEAL),
        ('LightGCN', 'lightgcn', BLUE),
        ('DirectAU', 'directau', PURPLE),
        ('BUIR', 'buir', BROWN),
        ('BPRMF', 'bprmf', GREEN),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65))
    for ax, tag, title in zip(axes, ['groc', 'ml1m'],
                              ['Grocery_and_Gourmet_Food (密度 0.095%)', 'ML_1MTOPK (密度 3.05%)']):
        x = np.arange(len(models)); w = 0.38
        hr_m, hr_s, nd_m, nd_s = [], [], [], []
        for _, k, _ in models:
            src = da_stats[f'{tag}_da'] if k == 'da' else stats[f'main_{tag}_{k}']
            hr_m.append(src['hr_m']); hr_s.append(src['hr_s'])
            nd_m.append(src['nd_m']); nd_s.append(src['nd_s'])
        cols = [c for _, _, c in models]
        b1 = ax.bar(x - w/2, hr_m, w, yerr=hr_s, capsize=2.2, color=cols, edgecolor='#333', lw=0.4)
        b2 = ax.bar(x + w/2, nd_m, w, yerr=nd_s, capsize=2.2, color=cols, alpha=0.45, hatch='//', edgecolor='#333', lw=0.4)
        for bars, errs in [(b1, hr_s), (b2, nd_s)]:
            for r, e in zip(bars, errs):
                ax.annotate(f'{r.get_height():.4f}', (r.get_x() + r.get_width()/2, r.get_height() + e + 0.008),
                            ha='center', va='bottom', fontsize=6.1, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([m for m, _, _ in models], fontsize=7.8, rotation=10)
        ax.set_ylim(0, max(hr_m) * 1.40)
        ax.set_title(title, fontsize=9.6, fontweight='bold')
        ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('test 指标（Mean ± Std）')
    axes[1].legend(
        handles=[Patch(facecolor=SLATE, edgecolor='#333', label='HR@20'),
                 Patch(facecolor=SLATE, alpha=0.45, hatch='//', edgecolor='#333', label='NDCG@20')],
        fontsize=8, frameon=False, loc='upper center', ncol=2
    )
    fig.suptitle('图 1  统一嵌入容量（emb_size=32）100 路采样主对比结果（1 正 + 99 负）', fontsize=10.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig3_main_results.png'), dpi=220)
    plt.close(fig)


def fig4_allrank():
    rows = list(csv.DictReader(open(os.path.join(BASE, 'results_allrank_5seed.csv'), encoding='utf-8-sig')))
    da_ar = {
        'Grocery_and_Gourmet_Food': (0.0681, 0.0009, 0.0288, 0.0002),
        'ML_1MTOPK': (0.1059, 0.0026, 0.0894, 0.0013),
    }
    order = [('GFormer-DA', RED), ('GFormer', ORANGE), ('SimGCL', TEAL),
             ('LightGCN', BLUE), ('DirectAU', PURPLE), ('BPRMF', GREEN)]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    for ax, ds, title in zip(axes, ['Grocery_and_Gourmet_Food', 'ML_1MTOPK'],
                             ['Grocery_and_Gourmet_Food (全库 8,713 物品)', 'ML_1MTOPK (全库 3,125 物品)']):
        x = np.arange(len(order)); w = 0.36
        r_m, r_s, n_m, n_s = [], [], [], []
        for m, _ in order:
            if m == 'GFormer-DA':
                rm, rs, nm, ns = da_ar[ds]
                r_m.append(rm); r_s.append(rs); n_m.append(nm); n_s.append(ns)
            else:
                sub = [r for r in rows if r['dataset'] == ds and r['model'] == m]
                rv = np.array([float(z['paper_Recall@20']) for z in sub])
                nv = np.array([float(z['paper_NDCG@20']) for z in sub])
                r_m.append(float(np.mean(rv))); r_s.append(float(np.std(rv, ddof=1)))
                n_m.append(float(np.mean(nv))); n_s.append(float(np.std(nv, ddof=1)))
        cols = [c for _, c in order]
        b1 = ax.bar(x - w/2, r_m, w, yerr=r_s, capsize=2.2, color=cols, edgecolor='#333', lw=0.4)
        b2 = ax.bar(x + w/2, n_m, w, yerr=n_s, capsize=2.2, color=cols, alpha=0.45, hatch='//', edgecolor='#333', lw=0.4)
        for bars, errs in [(b1, r_s), (b2, n_s)]:
            for r, e in zip(bars, errs):
                ax.annotate(f'{r.get_height():.4f}', (r.get_x() + r.get_width()/2, r.get_height() + e + 0.0015),
                            ha='center', va='bottom', fontsize=6.3, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([m for m, _ in order], fontsize=7.9, rotation=10)
        ax.set_ylim(0, max(max(r_m), max(n_m)) * 1.46)
        ax.set_title(title, fontsize=9.5, fontweight='bold')
        ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('论文口径全库排序指标（All-Rank）')
    axes[1].legend(
        handles=[Patch(facecolor=SLATE, edgecolor='#333', label='Recall@20 (All-Rank)'),
                 Patch(facecolor=SLATE, alpha=0.45, hatch='//', edgecolor='#333', label='NDCG@20 (All-Rank)')],
        fontsize=7.8, frameon=False, loc='upper center', ncol=2
    )
    fig.suptitle('图 2  全库排序（All-Rank）性能对比（双数据集论文口径对照）', fontsize=10.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig4_allrank_comparison.png'), dpi=220)
    plt.close(fig)


def fig5_ablation(stats):
    rows = list(csv.DictReader(open(os.path.join(BASE, 'results_clean.csv'), encoding='utf-8-sig')))
    def mean_seeds(prefix, seeds):
        vals_n, vals_h = [], []
        for r in rows:
            if re.sub(r'_s\d+\.txt$', '', r['log']) == prefix and int(r['seed']) in seeds:
                t = parse_metric_str(r['test'])
                vals_n.append(t['NDCG@20']); vals_h.append(t['HR@20'])
        return float(np.mean(vals_n)), float(np.mean(vals_h))

    groc_full_n, groc_full_h = mean_seeds('main_groc_gformer', {0, 1, 2})
    ml_full_n, ml_full_h = mean_seeds('main_ml1m_gformer', {0, 1})

    variants = [
        ('Unshared PNN (sp=0)', 'spnn0'),
        ('RM (随机掩码)', 'randmask'),
        ('-TE (去全局拓扑)', 'nopnn'),
        ('w/o Uniform-CL', 'nouniformcl'),
        ('-L_RD (b2=0)', 'b2zero'),
        ('w/o SSL (NoSSL)', 'truenossl'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for ax, tag, full_n, full_h, seeds, title in [
        (axes[0], 'groc', groc_full_n, groc_full_h, {0, 1, 2}, 'Grocery_and_Gourmet_Food (3 种子)'),
        (axes[1], 'ml1m', ml_full_n, ml_full_h, {0, 1}, 'ML_1MTOPK (2 种子)'),
    ]:
        deltas_n, deltas_h = [], []
        for _, vk in variants:
            vn, vh = mean_seeds(f'abl_{tag}_{vk}', seeds)
            deltas_n.append((vn / full_n - 1.0) * 100.0)
            deltas_h.append((vh / full_h - 1.0) * 100.0)
        y = np.arange(len(variants)); h = 0.36
        b1 = ax.barh(y - h/2, deltas_h, h, color=[RED if v < 0 else GREEN for v in deltas_h], alpha=0.88, label='Δ HR@20 (%)')
        b2 = ax.barh(y + h/2, deltas_n, h, color=[ORANGE if v < 0 else TEAL for v in deltas_n], alpha=0.75, hatch='//', label='Δ NDCG@20 (%)')
        for bars in (b1, b2):
            for r in bars:
                v = r.get_width()
                ax.annotate(f'{v:+.1f}%', (v + (0.3 if v >= 0 else -0.3), r.get_y() + r.get_height()/2),
                            va='center', ha='left' if v >= 0 else 'right', fontsize=7)
        ax.axvline(0, color='#333', lw=0.9)
        ax.set_yticks(y); ax.set_yticklabels([lbl for lbl, _ in variants], fontsize=8.3)
        ax.set_xlim(min(min(deltas_n), min(deltas_h)) - 5.5, max(max(deltas_n), max(deltas_h), 1.0) + 4.5)
        ax.set_xlabel('相对完整 GFormer 的变化（%）')
        ax.set_title(title, fontsize=9.5, fontweight='bold')
        ax.grid(axis='x', ls=':', alpha=0.5); ax.set_axisbelow(True)
    axes[1].legend(fontsize=7.8, frameon=False, loc='lower left')
    fig.suptitle('图 4  双数据集核心组件消融实验（区分 w/o SSL 与 w/o Uniform-CL）', fontsize=10.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig5_ablation_dual.png'), dpi=220)
    plt.close(fig)


def fig6_sparsity(stats):
    levels = [('Full\n(0% 丢边)', 'main_groc'), ('sp20\n(丢 20%)', 'rob_sp20'),
              ('sp50\n(丢 50%)', 'rob_sp50'), ('sp80\n(丢 80%)', 'rob_sp80')]
    models = [
        ('GFormer', 'gformer', ORANGE, 'o-', 2.2),
        ('LightGCN', 'lightgcn', BLUE, 's--', 1.7),
        ('SimGCL', 'simgcl', TEAL, '^-.', 1.7),
        ('DirectAU', 'directau', PURPLE, 'd:', 1.5),
        ('BPRMF', 'bprmf', GREEN, 'v:', 1.5),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
    x = np.arange(len(levels))
    for ax, metric, ylabel, title in [
        (axes[0], 'hr', 'test HR@20（3 种子均值）', '(a) HR@20 随稀疏度演变'),
        (axes[1], 'nd', 'test NDCG@20（3 种子均值）', '(b) NDCG@20 随稀疏度演变'),
    ]:
        for name, mk, col, sty, lw in models:
            ys = [stats[f'{pref}_{mk}'][f'{metric}_m'] for _, pref in levels]
            es = [stats[f'{pref}_{mk}'][f'{metric}_s'] for _, pref in levels]
            ax.errorbar(x, ys, yerr=es, fmt=sty, color=col, lw=lw, ms=5.5, capsize=2.5, label=name)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in levels], fontsize=8.5)
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9.5, fontweight='bold')
        ax.grid(ls=':', alpha=0.5); ax.set_axisbelow(True)
    gf_hr = stats['rob_sp80_gformer']['hr_m']
    lg_hr = stats['rob_sp80_lightgcn']['hr_m']
    axes[0].annotate(f'sp80 全局最优\nGFormer {gf_hr:.4f}\nvs LightGCN {lg_hr:.4f}',
                     xy=(3, gf_hr), xytext=(1.65, 0.31),
                     fontsize=7.3, color=ORANGE, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.0))
    axes[1].legend(fontsize=8, frameon=False, loc='upper right')
    fig.suptitle('图 5  分层稀疏鲁棒性演变（Grocery_sp20/50/80，保证 100% 活跃用户）', fontsize=10.4, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig6_sparsity_robustness.png'), dpi=220)
    plt.close(fig)


def fig7_noise_and_attention(stats):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.55))
    ax = axes[0]
    levels = [('0%', 'main_groc'), ('+10%', 'rob_noise10'), ('+20%', 'rob_noise20'), ('+30%', 'rob_noise30')]
    x = np.arange(len(levels))
    for name, mk, col, sty, lw in [
        ('GFormer', 'gformer', ORANGE, 'o-', 2.0),
        ('LightGCN', 'lightgcn', BLUE, 's--', 1.7),
        ('SimGCL', 'simgcl', TEAL, '^-.', 1.7),
        ('BPRMF', 'bprmf', GREEN, 'v:', 1.5),
    ]:
        ys = [stats[f'{pref}_{mk}']['hr_m'] for _, pref in levels]
        es = [stats[f'{pref}_{mk}']['hr_s'] for _, pref in levels]
        ax.errorbar(x, ys, yerr=es, fmt=sty, color=col, lw=lw, ms=5.0, capsize=2.5, label=name)
    ax.scatter([0, 2], [0.6170, 0.5859], marker='*', s=110, color=RED, zorder=6, label='GFormer-DA')
    ax.annotate('GFormer-DA\n0.5859 (+6.0%)', xy=(2, 0.5859), xytext=(2.05, 0.600),
                fontsize=7.1, color=RED, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=RED, lw=0.9))
    ax.set_xticks(x); ax.set_xticklabels([l for l, _ in levels], fontsize=8.5)
    ax.set_ylim(0.445, 0.635)
    ax.set_xlabel('训练图注入虚假噪声边比例')
    ax.set_ylabel('test HR@20')
    ax.set_title('(a) 噪声注入下的推荐性能变化（Grocery）', fontsize=9.4, fontweight='bold')
    ax.grid(ls=':', alpha=0.5); ax.legend(fontsize=7.2, frameon=False, loc='lower left', ncol=2)

    ax = axes[1]
    groups = ['均匀基线\n(无拓扑打分)', 'GFormer\n(L2=5.715)', 'GFormer-DA\n(L2=8.102)']
    true_m = [1.0000, 1.0228, 1.0155]
    noise_m = [1.0000, 0.9069, 0.9367]
    x2 = np.arange(3); w = 0.34
    b1 = ax.bar(x2 - w/2, true_m, w, color=GREEN, alpha=0.88, edgecolor='#333', lw=0.4, label='真实交互边（99,396 条）')
    b2 = ax.bar(x2 + w/2, noise_m, w, color=RED, alpha=0.85, edgecolor='#333', lw=0.4, label='注入噪声边（24,378 条）')
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f'{r.get_height():.4f}', (r.get_x() + r.get_width()/2, r.get_height() + 0.006),
                        ha='center', va='bottom', fontsize=7.0, fontweight='bold')
    ax.axhline(1.0, ls='--', color='#666', lw=0.8)
    ax.text(1.0, 1.075, 't=41.56\np=6.1e-226', ha='center', fontsize=6.9, color='#222',
            bbox=dict(boxstyle='round,pad=0.2', fc='#FFF6E5', ec=ORANGE, lw=0.7))
    ax.text(2.0, 1.075, 't=29.99\np=5.7e-70', ha='center', fontsize=6.9, color='#222',
            bbox=dict(boxstyle='round,pad=0.2', fc='#FDECEC', ec=RED, lw=0.7))
    ax.set_xticks(x2); ax.set_xticklabels(groups, fontsize=7.9)
    ax.set_ylim(0.75, 1.18)
    ax.set_ylabel('用户邻域内相对注意力（att / mean_u）')
    ax.set_title('(b) RQ6 机理诊断：真实边 vs 噪声边注意力权重', fontsize=9.4, fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=7.3, frameon=False, loc='lower left')

    fig.suptitle('图 6  抗噪声注入鲁棒性与 RQ6 协同理性去噪注意力诊断（Grocery_noise20）', fontsize=10.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig7_noise_and_attention.png'), dpi=220)
    plt.close(fig)


def fig8_lastfm(stats, da_stats):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45))
    ax = axes[0]
    labels = ['LightGCN', 'GFormer', 'SimGCL', 'GFormer-DA\n(本文创新)']
    hr_v = [stats['lfm_lightgcn']['hr_m'], stats['lfm_gformer_b2_1e-6']['hr_m'],
            stats['lfm_simgcl']['hr_m'], da_stats['lfm_da']['hr_m']]
    hr_e = [stats['lfm_lightgcn']['hr_s'], stats['lfm_gformer_b2_1e-6']['hr_s'],
            stats['lfm_simgcl']['hr_s'], da_stats['lfm_da']['hr_s']]
    nd_v = [stats['lfm_lightgcn']['nd_m'], stats['lfm_gformer_b2_1e-6']['nd_m'],
            stats['lfm_simgcl']['nd_m'], da_stats['lfm_da']['nd_m']]
    nd_e = [stats['lfm_lightgcn']['nd_s'], stats['lfm_gformer_b2_1e-6']['nd_s'],
            stats['lfm_simgcl']['nd_s'], da_stats['lfm_da']['nd_s']]
    cols = [BLUE, ORANGE, TEAL, RED]
    x = np.arange(len(labels)); w = 0.36
    b1 = ax.bar(x - w/2, hr_v, w, yerr=hr_e, capsize=2.4, color=cols, edgecolor='#333', lw=0.4)
    b2 = ax.bar(x + w/2, nd_v, w, yerr=nd_e, capsize=2.4, color=cols, alpha=0.45, hatch='//', edgecolor='#333', lw=0.4)
    for bars, errs in [(b1, hr_e), (b2, nd_e)]:
        for r, e in zip(bars, errs):
            ax.annotate(f'{r.get_height():.4f}', (r.get_x() + r.get_width()/2, r.get_height() + e + 0.004),
                        ha='center', va='bottom', fontsize=6.7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 0.315)
    ax.set_ylabel('ReChorus 全库排序指标（3 种子）')
    ax.set_title('(a) LastFM 框架全库排序对比', fontsize=9.3, fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)

    ax = axes[1]
    labels2 = ['LightGCN', 'GFormer', 'SimGCL', 'GFormer-DA\n(3种均值)', 'GFormer-DA\n(最佳种子)', '官方源码\n(参考上限)']
    r20 = [0.2145, 0.2178, 0.2205, 0.2282, 0.2338, 0.2368]
    n20 = [0.1989, 0.2011, 0.2056, 0.2093, 0.2121, 0.2166]
    cols2 = [BLUE, ORANGE, TEAL, RED, '#9E2A2B', GREEN]
    x2 = np.arange(len(labels2))
    b1 = ax.bar(x2 - w/2, r20, w, color=cols2, edgecolor='#333', lw=0.4)
    b2 = ax.bar(x2 + w/2, n20, w, color=cols2, alpha=0.45, hatch='//', edgecolor='#333', lw=0.4)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f'{r.get_height():.4f}', (r.get_x() + r.get_width()/2, r.get_height() + 0.004),
                        ha='center', va='bottom', fontsize=6.2, rotation=90)
    ax.axhline(0.2352, ls='--', lw=0.9, color='#333')
    ax.text(-0.42, 0.302, '虚线：原论文 Table 2 报告 Recall@20 = 0.2352', fontsize=7.0, color='#333', ha='left')
    ax.set_xticks(x2); ax.set_xticklabels(labels2, fontsize=7.1)
    ax.set_ylim(0, 0.325)
    ax.set_ylabel('论文口径指标（左 Recall@20 / 右 NDCG@20）')
    ax.set_title('(b) LastFM 论文口径全库排序对照', fontsize=9.3, fontweight='bold')
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)

    fig.suptitle('图 7  论文基准数据集 LastFM 双口径全库排序对照', fontsize=10.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig8_lastfm_benchmark.png'), dpi=220)
    plt.close(fig)


def parse_dev_curve(log_path):
    txt = open(log_path, encoding='utf-8', errors='ignore').read()
    eps, ndcgs = [], []
    for m in re.finditer(r'Epoch\s+(\d+)\s+loss=.*?dev=\(.*?NDCG@20:([0-9.]+)', txt):
        eps.append(int(m.group(1)))
        ndcgs.append(float(m.group(2)))
    return eps, ndcgs


def fig9_convergence():
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4))
    series = [
        ('GFormer-DA', 'da', RED, '-', 2.2),
        ('GFormer', 'gformer', ORANGE, '-', 1.8),
        ('SimGCL', 'simgcl', TEAL, '-.', 1.6),
        ('LightGCN', 'lightgcn', BLUE, '--', 1.7),
        ('DirectAU', 'directau', PURPLE, ':', 1.5),
        ('BPRMF', 'bprmf', GREEN, ':', 1.5),
    ]
    for ax, tag, title, xmax in [
        (axes[0], 'groc', 'Grocery_and_Gourmet_Food (seed=0)', 160),
        (axes[1], 'ml1m', 'ML_1MTOPK (seed=0)', 125),
    ]:
        for name, mk, col, sty, lw in series:
            if mk == 'da':
                p = os.path.join(BASE, 'log', 'GFormerDA', f'{tag}_da_s0.txt')
            else:
                p = os.path.join(BASE, 'log', 'CleanExp', 'main5', f'main_{tag}_{mk}_s0.txt')
            if not os.path.exists(p):
                continue
            eps, vals = parse_dev_curve(p)
            ax.plot(eps, vals, sty, color=col, lw=lw, label=name)
            best_i = int(np.argmax(vals))
            ax.scatter([eps[best_i]], [vals[best_i]], color=col, s=28, zorder=5)
        ax.set_xlabel('训练 Epoch')
        ax.set_ylabel('验证集 dev NDCG@20')
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=9.5, fontweight='bold')
        ax.grid(ls=':', alpha=0.5)
    axes[1].legend(fontsize=7.6, frameon=False, loc='lower right', ncol=2)
    fig.suptitle('图 3  各模型验证集收敛曲线对比（圆点标示最佳验证轮次）', fontsize=10.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig9_convergence_curves.png'), dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    for old_f in os.listdir(OUT):
        if old_f.endswith('.png'):
            os.remove(os.path.join(OUT, old_f))
    st = load_clean_groups()
    da = load_da_stats()
    fig1_innovation_architecture()
    fig2_diagnosis_hypotheses()
    fig3_main(st, da)
    fig4_allrank()
    fig5_ablation(st)
    fig6_sparsity(st)
    fig7_noise_and_attention(st)
    fig8_lastfm(st, da)
    fig9_convergence()
    for f in sorted(os.listdir(OUT)):
        print(' ', f, os.path.getsize(os.path.join(OUT, f)), 'bytes')
