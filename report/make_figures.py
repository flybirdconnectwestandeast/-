# -*- coding: utf-8 -*-
"""Generate the 7 report figures from the measured numbers (matplotlib, CJK font)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
os.makedirs(OUT, exist_ok=True)

GREY = '#4C78A8'; ORANGE = '#F58518'; GREEN = '#54A24B'; RED = '#E45756'; PURPLE = '#B279A2'; TEAL = '#72B7B2'
COLORS = {'GFormer': ORANGE, 'LightGCN': GREY, 'BPRMF': GREEN, 'DirectAU': PURPLE}

grocery = {'GFormer': (.5756, .3034), 'LightGCN': (.6059, .3213), 'BPRMF': (.5499, .2897), 'DirectAU': (.5009, .2659)}
ml1m = {'GFormer': (.7088, .3351), 'LightGCN': (.7056, .3457), 'BPRMF': (.7491, .3649), 'DirectAU': (.3953, .1612)}

# LastFM 上的逐 epoch 轨迹（论文口径 Recall@20）
OFF_EP = [0,3,6,9,12,15,18,21,24,27,30,33,36,39,42,45,48,51,54,57,60,63,66,69,72,75,78,81,84,87,90,93,96,99,100]
OFF_R20 = [.0557,.1438,.1519,.1634,.1760,.1858,.1932,.2014,.2068,.2114,.2159,.2196,.2225,.2246,.2269,.2284,
           .2297,.2305,.2311,.2316,.2332,.2331,.2341,.2341,.2355,.2349,.2355,.2351,.2354,.2364,.2361,.2367,.2366,.2368,.2368]
PORT_EP = [6,12,18,24,30,36,42,48,54,60,66,72,78,84,90,96,100]
PORT_S0 = [.1538,.1865,.2015,.2061,.2101,.2074,.2060,.2044,.2005,.1963,.1936,.1911,.1886,.1853,.1837,.1813,.1809]
PORT_S500 = [.1565,.1921,.2017,.2063,.2082,.2052,.2044,.2008,.1986,.1959,.1903,.1883,.1852,.1827,.1804,.1779,.1766]
PORT_OI = [.1435,.1759,.1953,.2029,.2081,.2082,.2084,.2055,.2032,.2023,.1989,.1955,.1939,.1907,.1870,.1849,.1840]


def fig_main():
    models = list(grocery.keys())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for ax, data, title in zip(axes, [grocery, ml1m], ['Grocery_and_Gourmet_Food', 'ML_1MTOPK']):
        x = np.arange(len(models)); w = 0.38
        hr = [data[m][0] for m in models]; nd = [data[m][1] for m in models]
        b1 = ax.bar(x - w/2, hr, w, color=[COLORS[m] for m in models])
        b2 = ax.bar(x + w/2, nd, w, color=[COLORS[m] for m in models], alpha=0.5, hatch='//')
        for bars in (b1, b2):
            for r in bars:
                ax.annotate('%.4f' % r.get_height(), (r.get_x() + r.get_width()/2, r.get_height()),
                            ha='center', va='bottom', fontsize=6.3, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(models)
        ax.set_ylim(0, max(max(hr), max(nd)) * 1.30)
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('test 指标（左柱 HR@20 / 右柱 NDCG@20）')
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(facecolor=GREY, label='HR@20'), Patch(facecolor=GREY, alpha=0.5, hatch='//', label='NDCG@20')],
                   fontsize=7.5, frameon=False, loc='upper right')
    fig.suptitle('图 1  主结果对比：GFormer vs 三个同类别基线', fontsize=10.5, y=0.99)
    fig.text(0.99, 0.01, '注：ML-1M 上 DirectAU 仅 20 epoch（pdist 复杂度限制），应视为下界',
             ha='right', fontsize=6.5, color='#666')
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'fig1_main_results.png'), dpi=220); plt.close(fig)


def fig_ablation():
    items = [('-L_RD (b2=0)', -10.1), ('-TE (去全局拓扑)', -8.2), ('FIX (正则+初始化)', -2.9),
             ('RM (随机掩码)', -1.9), ('no-SSL (去对比损失)', 3.0)]
    labels = [i[0] for i in items]; vals = [i[1] for i in items]
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    bars = ax.barh(labels, vals, color=[RED if v < 0 else GREEN for v in vals], alpha=0.85)
    for r, v in zip(bars, vals):
        ax.annotate('%+.1f%%' % v, (v + (0.25 if v >= 0 else -0.25), r.get_y() + r.get_height()/2),
                    va='center', ha='left' if v >= 0 else 'right', fontsize=8)
    ax.axvline(0, color='#333', lw=0.8); ax.set_xlim(-13, 5.5)
    ax.set_xlabel('相对完整模型的 test HR@20 变化（%）')
    ax.set_title('图 2  Grocery 消融（40 epoch, b2=1）', fontsize=10)
    ax.grid(axis='x', ls=':', alpha=0.5); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_ablation.png'), dpi=220); plt.close(fig)


def fig_density():
    pts = [('Grocery 全量 (0.95%)', 0.95, 11.9, GREY), ('Grocery-sp50 (0.05%)', 0.05, 3.5, GREY),
           ('Grocery-sp80 (0.02%)', 0.02, 2.3, GREY), ('LastFM (0.18%)', 0.18, -11.7, RED)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.scatter([p[1] for p in pts[:3]], [p[2] for p in pts[:3]], s=55, c=GREY, zorder=3, label='Grocery 家族（稀疏化）')
    ax.scatter([pts[3][1]], [pts[3][2]], s=55, c=RED, zorder=3, label='LastFM（论文原始数据）')
    ax.plot([p[1] for p in pts[:3]], [p[2] for p in pts[:3]], '--', c=GREY, lw=1.1, alpha=0.7)
    for label, x, y, c in pts:
        ax.annotate('%s\n%+.1f%%' % (label, y), (x, y), textcoords='offset points', xytext=(9, 5), fontsize=7, color=c)
    ax.axhline(0, color='#333', lw=0.8); ax.set_xscale('log')
    ax.set_xlabel('训练集密度（对数轴）'); ax.set_ylabel('b2=1 相对 b2=1e-6 的 HR@20 变化（%）')
    ax.set_title('图 3  lambda1(b2) 的最优取向不随密度单调变化', fontsize=10)
    ax.grid(ls=':', alpha=0.5); ax.set_axisbelow(True); ax.legend(fontsize=7.5, frameon=False, loc='lower left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_lambda1_density.png'), dpi=220); plt.close(fig)


def fig_keeprate():
    kr = [0.5, 0.9, 0.99]; hr = [.5882, .5780, .5666]; nd = [.3116, .3060, .2958]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot(kr, hr, 'o-', color=ORANGE, label='HR@20')
    ax.plot(kr, nd, 's--', color=GREY, label='NDCG@20')
    for k, a, b in zip(kr, hr, nd):
        ax.annotate('%.4f' % a, (k, a), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7)
        ax.annotate('%.4f' % b, (k, b), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=7)
    ax.set_xlabel('keep_rate（encoder 视图保留比例）'); ax.set_ylabel('test 指标')
    ax.set_xticks(kr); ax.set_ylim(0.28, 0.61)
    ax.set_title('图 4  keep_rate 扫描：单调下降，未见论文所述倒 U', fontsize=10)
    ax.grid(ls=':', alpha=0.5); ax.set_axisbelow(True); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig4_keep_rate.png'), dpi=220); plt.close(fig)


def fig_degradation():
    models = ['GFormer', 'LightGCN', 'BPRMF']
    sp50 = [-19.0, -24.5, -23.7]; sp80 = [-40.8, -42.5, -39.8]
    x = np.arange(len(models)); w = 0.35
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    b1 = ax.bar(x - w/2, sp50, w, color=GREY, label='Grocery-sp50（丢 50%）')
    b2 = ax.bar(x + w/2, sp80, w, color=PURPLE, alpha=0.85, label='Grocery-sp80（丢 80%）')
    for bars in (b1, b2):
        for r in bars:
            ax.annotate('%.1f%%' % r.get_height(), (r.get_x() + r.get_width()/2, r.get_height()), ha='center', va='top', fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel('test HR@20 相对全量的变化（%）'); ax.set_ylim(-50, 0)
    ax.set_title('图 5  稀疏化后的退化率', fontsize=10)
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True); ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig5_sparsity_degradation.png'), dpi=220); plt.close(fig)


def fig_reproduction():
    groups = ['论文报告值', '官方代码本机复跑', 'ReChorus 移植版']
    r20 = [.2352, .2368, .2101]; n20 = [.2145, .2166, .1893]
    x = np.arange(len(groups)); w = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    b1 = ax.bar(x - w/2, r20, w, color=[GREY, TEAL, ORANGE], label='Recall@20')
    b2 = ax.bar(x + w/2, n20, w, color=[GREY, TEAL, ORANGE], alpha=0.5, hatch='//', label='NDCG@20')
    for bars in (b1, b2):
        for r in bars:
            ax.annotate('%.4f' % r.get_height(), (r.get_x() + r.get_width()/2, r.get_height()), ha='center', va='bottom', fontsize=7)
    ax.axhline(0.2352, ls='--', lw=0.9, color='#333')
    ax.text(2.42, 0.2405, '虚线 = 论文 Recall@20 (0.2352)', fontsize=7, color='#333', ha='right')
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 0.29)
    ax.set_ylabel('LastFM 上的指标（论文口径）')
    ax.set_title('图 6  论文结果的可复现性：官方代码 ≈ 论文，移植版低约 11%', fontsize=10)
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True); ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig6_paper_reproduction.png'), dpi=220); plt.close(fig)


def fig_curves():
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(OFF_EP, OFF_R20, '-', color=GREY, lw=1.8, label='官方实现（HKUDS/GFormer, PyTorch）')
    ax.plot(PORT_EP, PORT_S0, '--', color=ORANGE, lw=1.6, marker='o', ms=3, label='ReChorus 移植版（seed 0）')
    ax.plot(PORT_EP, PORT_S500, ':', color=ORANGE, lw=1.4, label='ReChorus 移植版（seed 500）')
    ax.plot(PORT_EP, PORT_OI, '-.', color=PURPLE, lw=1.3, label='移植版 + 官方初始化（消融）')
    ax.axhline(0.2352, ls='--', lw=0.9, color='#333')
    ax.text(2, 0.2375, '论文 Recall@20 = 0.2352', fontsize=7, color='#333')
    ax.axvline(30, ls=':', lw=1.0, color='#888')
    ax.annotate('ep30：两条曲线开始分叉\n（移植版见顶回落，官方继续上升）', xy=(30, 0.212), xytext=(38, 0.155),
                fontsize=7.5, arrowprops=dict(arrowstyle='->', lw=0.8, color='#555'))
    ax.set_xlabel('训练 epoch'); ax.set_ylabel('Recall@20（论文口径，逐用户 all-rank）')
    ax.set_xlim(0, 102); ax.set_ylim(0.04, 0.25)
    ax.set_title('图 7  同一数据/协议下两种实现的收敛曲线对比（LastFM）', fontsize=10)
    ax.grid(ls=':', alpha=0.5); ax.set_axisbelow(True); ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig7_framework_curves.png'), dpi=220); plt.close(fig)


def fig_sampler():
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    # (a) 注意力取值多样性
    ax = axes[0]
    labels = ['训练后\n（正则把 sampler.pnn 压到 1e-7）', '重新初始化\n（官方默认 kaiming）']
    vals = [138 / 123617 * 100, 38467 / 123625 * 100]
    bars = ax.bar(labels, vals, color=[RED, GREEN], alpha=0.85, width=0.55)
    for r, v in zip(bars, vals):
        ax.annotate('%.2f%%' % v, (r.get_x() + r.get_width()/2, v), ha='center', va='bottom', fontsize=8)
    ax.set_ylim(0, 38)
    ax.set_ylabel('att_edge 不同取值占比（%）')
    ax.set_title('(a) 理由采样的注意力几乎退化为常数', fontsize=9)
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    # (b) sampler.pnn 权重范数
    ax = axes[1]
    w = [3.1e-6, 0.45]
    bars = ax.bar(['训练后', '初始化'], w, color=[RED, GREEN], alpha=0.85, width=0.55)
    ax.set_yscale('log'); ax.set_ylim(1e-7, 2)
    for r, v in zip(bars, w):
        ax.annotate('%.1e' % v, (r.get_x() + r.get_width()/2, v), ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('|| sampler.pnn || (log)')
    ax.set_title('(b) 采样器参数被 L2 正则压成“死参数”', fontsize=9)
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True)
    fig.suptitle('图 8  创新点一：理由感知掩码为何不生效（诊断证据）', fontsize=10.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, 'fig8_sampler_degeneracy.png'), dpi=220); plt.close(fig)


def fig_nossl():
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    groups = ['Grocery', 'ML-1M']
    full = [.5756, .7088]; nossl = [.5927, .7248]
    err = [.5756 * 0.009, .7088 * 0.017]   # seed 0/1 极差（相对）
    x = np.arange(2); w = 0.32
    ax.bar(x - w/2, full, w, yerr=err, capsize=4, color=GREY, label='完整 GFormer')
    ax.bar(x + w/2, nossl, w, yerr=[0, 0], color=GREEN, alpha=0.85, label='去掉两项对比 SSL')
    for i, (a, b) in enumerate(zip(full, nossl)):
        ax.annotate('%.4f' % a, (i - w/2, a), textcoords='offset points', xytext=(0, -14), ha='center', fontsize=7.5)
        ax.annotate('%.4f' % b, (i + w/2, b), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7.5)
        ax.annotate('+%.1f%%' % ((b / a - 1) * 100), (i, max(a, b) + 0.02), ha='center', fontsize=9, color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(0, 0.86); ax.set_ylabel('test HR@20')
    ax.set_title('图 9  创新点二：去掉对比自监督反而更好（误差棒 = 两个 seed 的极差）', fontsize=9.5)
    ax.grid(axis='y', ls=':', alpha=0.5); ax.set_axisbelow(True); ax.legend(fontsize=7.5, frameon=False, loc='upper left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig9_no_ssl.png'), dpi=220); plt.close(fig)


if __name__ == '__main__':
    fig_main(); fig_ablation(); fig_density(); fig_keeprate(); fig_degradation(); fig_reproduction(); fig_curves()
    fig_sampler(); fig_nossl()
    for f in sorted(os.listdir(OUT)):
        print(' ', f, os.path.getsize(os.path.join(OUT, f)), 'bytes')