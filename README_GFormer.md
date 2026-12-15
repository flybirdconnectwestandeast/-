# GFormer 复现与改进实验（ReChorus 2.0）

本仓库在 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus) 基础上，移植并系统修复了 SIGIR 2023 论文 **Graph Transformer for Recommendation (GFormer)**，并在统一容量（`emb_size=32`）、充分收敛预算、多随机种子（5 seeds）及双评测口径（`1+99` 采样与全库 `All-Rank`）下与 5 个代表性算法（`LightGCN`、`SimGCL`、`BPRMF`、`DirectAU`、`BUIR`）进行了完整对比、消融与鲁棒性研究。

## 1. 环境与依赖安装

已验证运行环境：
- **Python 3.10.21**，**PyTorch 2.7.1+cu118**（CUDA 11.8）
- `numpy 2.2.6`、`pandas 2.3.3`、`scipy 1.15.3`、`scikit-learn 1.7.2`、`tqdm 4.70.1`、`PyYAML 6.0.3`、`networkx 3.4.2`、`matplotlib 3.10.9`
- 可选（仅重新编译报告 PDF 时需要）：`pypdf 7.3.0`、`reportlab 5.1.0`

```bash
# 推荐：先按本机 CUDA 版本安装 PyTorch（以 CUDA 11.8 为例；CPU 环境可跳过此行）
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118

# 再安装其余全部依赖（已移除原仓库不可 pip 安装的 conda/标准库条目）
pip install -r requirements.txt
```

## 2. 仓库目录分层与核心文件

```text
ReChorus/
├── README.md                              # ReChorus 2.0 框架总览与作业入口
├── README_GFormer.md                      # GFormer 复现、改进与一键运行指南
├── requirements.txt                       # Python 依赖清单
├── results_clean.csv                      # 全部干净实验汇总（含 5 种子主对比、消融、稀疏/抗噪与 GFormer-DA）
├── results_allrank_5seed.csv              # 双数据集 6 模型 × 5 种子双口径全库排序（All-Rank）汇总
├── data/                                  # 数据集目录（格式规范见 data/README.md）
│   ├── Grocery_and_Gourmet_Food/          # ReChorus 自带稀疏电商基准（已随仓附带）
│   └── MovieLens_1M/build_ML_1MTOPK.py    # ML_1MTOPK 构造脚本
├── src/                                   # 核心源码（框架分层规范见 src/README.md）
│   ├── main.py                            # ReChorus 统一命令行入口
│   ├── helpers/                           # Reader / Runner 调度层（含 GFormerRunner.py）
│   ├── models/general/                    # 通用推荐模型层（GFormer / GFormerPlus / SimGCL / 消融与基线）
│   └── _*.py                              # 批量实验、双口径全库评测、RQ6 注意力与统计脚本
├── report/                                # 实验报告、实测插图与 PDF 编译脚本
│   ├── GFormer_reproduction_report.md     # 报告 Markdown 源文件
│   ├── GFormer_reproduction_report_sigir.pdf  # ACM SIGIR 双栏会议版 PDF（6 页）
│   ├── GFormer_reproduction_report.pdf    # 标准单栏学术版 PDF（9 页）
│   ├── figs/                              # 9 张实测高精度插图
│   └── make_figures.py / md2sigir_html.py / md2html.py
└── scripts/setup_github.ps1               # GitHub 推送辅助脚本
```

### 核心新增与修改文件说明

| 文件 | 说明 |
|---|---|
| `src/models/general/GFormer.py` | **GFormer 模型本体（已修复）**：排除 1-indexed 保留槽位 `0` 的虚节点污染；默认 `--reg_mode model --pnn_init official` 防止 `sampler.pnn` 归零；修复 `_normalize_adj` 非对称 `AD⁻¹` Bug 为对称 `D^{-1/2}AD^{-1/2}`（独立核验误差 `7.45e-9`）；支持 `--share_pnn 1`、`sp.csgraph` 最短路、GPU Efraimidis-Spirakis 精确无放回采样与 `eval()` 缓存 |
| `src/models/general/GFormerPlus.py` | **本文改进模型 `GFormer-DA`**：解耦式掩码解码器头（`--decouple_dec 1`，消除训练—推理表征偏移与梯度劫持）、显式点积重构（`--mae_weight 0.1`）、对称推理图（`--sym_norm 1`）与论文式 (15) 真余弦 `L_CIR`（`--true_cir 1`） |
| `src/helpers/GFormerRunner.py` | 训练循环：梯度裁剪（`max_norm=20`）、保留第 0 列正样本对齐、GPU 张量批切片加速 |
| `src/models/general/SimGCL.py` | 新增同赛道 **GNN + SSL** 基线（SIGIR 2022），与 `LightGCN` / `GFormer` 共享 2 层图卷积主干 |
| `src/models/general/GFormerAblation.py` | 消融变体：`GFormerNoPNN`（`-TE`）、`GFormerRandomMask`（`RM`）、`GFormerNoSSL`（**真 `w/o SSL`**：关闭掩码视图与全部对比损失，区分仅置零 `ssl_reg` 的 `w/o Uniform-CL`） |
| `src/models/general/GFormerNoPNN.py` / `GFormerRandomMask.py` / `GFormerNoSSL.py` | 上述消融变体的 `--model_name` 模块入口 |
| `src/_fix_1indexed.py` | 将 0-indexed 原始转换数据集（`lastfm`/`ifashion`/`Yelp`）幂等平移为 ReChorus 1-indexed 规范，消除 `item_id=0` 负采样遗漏与 `test_all=1` 正样本 `-inf` 覆写缺陷 |
| `src/_make_sparse.py` | 分层稀疏数据构造（`Grocery_sp20` / `sp50` / `sp80`），保证每用户至少保留 1 条训练交互，避免退化为纯冷启动孤立点 |
| `src/_make_noisy.py` | 抗噪实验数据构造（`Grocery_noise10` / `noise20` / `noise30`），注入 10%–30% 随机虚假边并记录 `noisy_edges.csv` |
| `src/_analyze_attention.py` | RQ6 理性发现机理诊断：对比模型在用户邻域内赋予真实交互边与注入噪声边的相对注意力分布及统计显著性 |
| `src/_verify_protocol.py` / `src/_eval_allrank_batch.py` | 双口径全库排序评测（论文逐用户 `Recall@K/NDCG@K` + 框架逐样本 `HR@K/NDCG@K`）及 5 种子批量评测 |
| `src/_run_experiments.py` / `src/_validate_gformer_plus.py` | 断点可恢复的多阶段批量实验驱动脚本与 `GFormer-DA` 多基准受控验证脚本 |
| `src/_collect_results.py` / `src/_summarize_stats.py` | 日志解析汇总与多随机种子 `Mean ± Std` + 配对 $t$ 检验脚本 |

## 3. 数据准备与一键复现

### 3.1 原始数据获取与目录构建

为控制 GitHub 仓库体积，`.gitignore` 已排除体量较大的衍生与外部数据目录，各基准数据集的获取与构建方式如下：

1. **`Grocery_and_Gourmet_Food`（框架自带，已随仓库附带）**
   - 直接位于 `data/Grocery_and_Gourmet_Food/{train,dev,test}.csv`，克隆后即可开箱运行。
2. **`ML_1MTOPK`（框架自带 MovieLens-1M 衍生基准）**
   - 从 GroupLens 下载原始压缩包：[ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip)；
   - 解压使 `ratings.dat` 与 `movies.dat` 位于 `data/MovieLens_1M/ml-1m/ml-1m/`（即 `data/MovieLens_1M/ml-1m/ml-1m/ratings.dat`）；
   - 执行构建脚本自动生成 `data/ML_1MTOPK/{train,dev,test}.csv` 与 `item_meta.csv`（6,032 用户 / 3,125 物品 / 568,761 训练交互）：
     ```bash
     python data/MovieLens_1M/build_ML_1MTOPK.py
     ```
3. **`lastfm`（可选，用于复现原论文 Table 2 跨框架对照）**
   - 从原论文官方仓库 [HKUDS/GFormer](https://github.com/HKUDS/GFormer) 获取 `Datasets/lastfm/{trnMat,tstMat}.pkl`，按 [data/README.md](data/README.md) 的 `user_id \t item_id \t time` 格式导出至 `data/lastfm/{train,dev,test}.csv`；
   - 运行 `python src/_fix_1indexed.py` 确保严格满足 ReChorus 1-indexed 编码规范。
4. **分层稀疏与噪声鲁棒数据集（`Grocery_sp20/50/80`、`Grocery_noise10/20/30`）**
   - 直接由仓库自带的 `Grocery_and_Gourmet_Food` 通过下方脚本一键生成。

### 3.2 一键复现命令

```bash
# 1. 构建 ML_1MTOPK（需先按 3.1 节放置 ml-1m 原始文件），并生成稀疏/噪声数据集与 1-indexed 校验
python data/MovieLens_1M/build_ML_1MTOPK.py
python src/_fix_1indexed.py
python src/_make_sparse.py
python src/_make_noisy.py

# 2. 按阶段运行完整实验队列（支持断点续跑，日志保存于 log/CleanExp/）
python src/_run_experiments.py --phase calib
python src/_run_experiments.py --phase main5
python src/_run_experiments.py --phase lastfm,ablation,robust_noise,robust_sparse

# 3. 汇总 CSV、全库排序双口径评测、统计显著性检验与 RQ6 注意力诊断
python src/_collect_results.py log results_clean.csv
python src/_eval_allrank_batch.py
python src/_summarize_stats.py results_clean.csv main_
python src/_analyze_attention.py --dataset Grocery_noise20 --path data/ \
  --ckpt model/CleanExp/robust_noise/rob_noise20_gformer_s0.pt --reg_mode model --pnn_init official --share_pnn 1

# 4. 验证本文改进模型 GFormer-DA（Grocery / ML_1MTOPK / Noise20 / sp80 / lastfm）
python src/_validate_gformer_plus.py stage1
python src/_validate_gformer_plus.py stage2
```

> 单轮耗时参考（RTX 4060 Laptop 8GB）：`Grocery_and_Gourmet_Food` 约 `3.5 秒/epoch`（完整训练约 2.5 分钟）；`ML_1MTOPK` 约 `16 秒/epoch`；`lastfm` 约 `2 秒/epoch`。

## 4. 核心实验结果（统一 `emb_size=32`，5 随机种子 `Mean ± Std`）

### 4.1 主对比实验（`1 正 + 99 负` 采样评测）

| 数据集 | **`GFormer-DA` (5 seeds)** | GFormer | SimGCL | LightGCN | DirectAU | BUIR | BPRMF |
|---|---|---|---|---|---|---|---|
| `Grocery` `HR@20` | **`.6165 ± .0025`** | `.5956 ± .0027` | `.5827 ± .0029` | `.6062 ± .0012` | `.5494 ± .0018` | `.5636 ± .0100` | `.5355 ± .0061` |
| `Grocery` `NDCG@20` | **`.3321 ± .0008`** | `.3111 ± .0017` | `.3122 ± .0010` | `.3223 ± .0004` | `.2882 ± .0013` | `.2899 ± .0108` | `.2793 ± .0033` |
| `ML_1MTOPK` `HR@20` | `.7224 ± .0046` | `.7086 ± .0141` | `.7286 ± .0042` | `.7327 ± .0030` | `.7120 ± .0039` | `.6800 ± .0076` | **`.7438 ± .0049`** |
| `ML_1MTOPK` `NDCG@20` | `.3485 ± .0022` | `.3383 ± .0081` | `.3511 ± .0030` | `.3571 ± .0011` | `.3395 ± .0026` | `.3181 ± .0069` | **`.3634 ± .0035`** |

### 4.2 关键场景优势、2×2 隔离验证与跨框架对照

- **`GFormer-DA` 解耦对齐改进（5 种子实测）**：直接对 5 种子收敛权重前向审计表明，原版耦合解码分支范数高达编码骨架的 `1.16×`（`Grocery`）与 `2.55×`（`ML_1MTOPK`），导致训练—推理余弦相似度降至 `0.7242 / 0.0663` 并引发 `ML_1MTOPK` `s3/s4` 第 7/9 轮崩溃；解耦后余弦相似度恢复至 `0.9814 / 0.9958`。在 `Grocery` 夺得 100 路与双口径全库第一（全库 Paper `R@20 / N@20 = .0681 / .0288`，较原版 `+14.6% / +20.5%`, $p=0.0005 / p<0.0001$）；在 `ML_1MTOPK` 全库达 `.1059 / .0894`（反超 `SimGCL` 与 `DirectAU`，方差压降 `67%~73%`）；在 `Grocery_noise20` 达 `.5859 / .3121`（超原版 `+6.0% / +10.6%`）。双数据集 2×2 隔离验证证实 `+DecOnly` 解耦解码器贡献约 90% 核心增益，超球面余弦正则作为解耦后辅助项进一步提升 100 路排序并加速收敛。
- **跨软件框架对照（官方独立 PyTorch `HKUDS/GFormer` vs ReChorus 2.0）**：在相同划分下，`lastfm` 官方源码复现 `.2368 / .2166` 与原论文 Table 2（`.2352 / .2145`）对齐；ReChorus 2.0 借助向量化 `csgraph` 实现 `1.4×~4.1×` 训练提速，且在更严苛的验证集早停协议下，`GFormer-DA` 在两套作业数据集上全面超越官方独立 PyTorch 源码（`Grocery`: `.0681` vs `.0670`；`ML_1MTOPK`: `.1059` vs `.0983`）。
- **极端稀疏鲁棒性与适用边界（`Grocery_sp80`，丢弃 80% 训练边，3 seeds）**：耦合版 `GFormer` 取得全局最优 **`HR@20 = .3648 ± .0039 / NDCG@20 = .1640 ± .0012`**（显著超越 `LightGCN` `.3468`, $p=0.030$ 与 `SimGCL` `.3229`, $p=0.021$）；`GFormer-DA` 为 `.3433 / .1567`，表明极度破碎图上全局锚点桥接具有独特价值。
- **RQ6 理性注意力去噪诊断（`Grocery_noise20`）**：`GFormer`（`1.0228 vs 0.9069`, $p=6.11\times 10^{-226}$）与 `GFormer-DA`（`1.0155 vs 0.9367`, $p=5.68\times 10^{-70}$）均证实真实交互边获得显著高于虚假噪声边的注意力权重。

## 5. 实验报告与复现图表

- ACM SIGIR 双栏会议版报告：[report/GFormer_reproduction_report_sigir.pdf](report/GFormer_reproduction_report_sigir.pdf)
- 标准单栏学术版报告：[report/GFormer_reproduction_report.pdf](report/GFormer_reproduction_report.pdf)
- 报告 Markdown 源码与制图/排版脚本：`report/GFormer_reproduction_report.md`、`report/make_figures.py`、`report/md2sigir_html.py`、`report/md2html.py`
- 实验汇总数据：`results_clean.csv`、`results_allrank_5seed.csv`
