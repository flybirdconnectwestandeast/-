# GFormer 复现与改进实验（ReChorus 2.0）

本仓库在 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus) 基础上，移植并系统修复了 SIGIR 2023 论文 **Graph Transformer for Recommendation (GFormer)**，并在统一容量（`emb_size=32`）、充分收敛预算、多随机种子（5 seeds）及双评测口径（`1+99` 采样与全库 `All-Rank`）下与 5 个代表性算法（`LightGCN`、`SimGCL`、`BPRMF`、`DirectAU`、`BUIR`）进行了完整对比、消融与鲁棒性研究。

## 1. 环境

- Python 3.10，PyTorch 2.7.1+cu118，numpy 2.2.6，scipy 1.15.3，networkx 3.4.2
- 安装依赖：`pip install -r requirements.txt`

## 2. 新增与修复的核心文件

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

```bash
# 1. 修正 1-indexed 规范并生成分层稀疏与噪声扰动数据集
python src/_fix_1indexed.py
python src/_make_sparse.py
python src/_make_noisy.py

# 2. 按阶段运行完整实验队列（支持断点续跑，日志保存于 log/CleanExp/）
python src/_run_experiments.py --phase calib
python src/_run_experiments.py --phase main5
python src/_run_experiments.py --phase lastfm,ablation,robust_noise,robust_sparse

# 3. 汇总 CSV、全库排序双口径评测、统计显著性检验与 RQ6 注意力诊断
python src/_collect_results.py log/CleanExp results_clean.csv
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

| 数据集 | **`GFormer-DA` (3 seeds)** | GFormer (Repaired) | SimGCL | LightGCN | DirectAU | BUIR | BPRMF |
|---|---|---|---|---|---|---|---|
| `Grocery` `HR@20` | **`.6170 ± .0031`** | `.5956 ± .0027` | `.5827 ± .0029` | `.6062 ± .0012` | `.5494 ± .0018` | `.5636 ± .0100` | `.5355 ± .0061` |
| `Grocery` `NDCG@20` | **`.3318 ± .0009`** | `.3111 ± .0017` | `.3122 ± .0010` | `.3223 ± .0004` | `.2882 ± .0013` | `.2899 ± .0108` | `.2793 ± .0033` |
| `ML_1MTOPK` `HR@20` | `.7228 ± .0052` | `.7086 ± .0141` | `.7286 ± .0042` | `.7327 ± .0030` | `.7120 ± .0039` | `.6800 ± .0076` | **`.7438 ± .0049`** |
| `ML_1MTOPK` `NDCG@20` | `.3478 ± .0025` | `.3383 ± .0081` | `.3511 ± .0030` | `.3571 ± .0011` | `.3395 ± .0026` | `.3181 ± .0069` | **`.3634 ± .0035`** |

### 4.2 关键场景优势与机理验证

- **`GFormer-DA` 解耦对齐突破**：消除耦合解码器范数膨胀（`1.93 / 7.34`）导致的训练—推理偏移（`cos=0.661 / 0.244`）后，在 `Grocery` 夺得 100 路与双口径全库全场第一（全库 Paper `Recall@20 / NDCG@20 = .0680 / .0288`，较原版涨 `+14.5% / +20.0%`）；在 `ML_1MTOPK` 全库达 `.1051 / .0889`（反超 `SimGCL` 且方差降低 `63%`）；在 `Grocery_noise20` 达 `.5859 / .3121`（超原版 `+6.0% / +10.6%`）；在 `lastfm` 达 ReChorus `.2463 ± .0055 / .1117 ± .0010`（论文口径最佳 `.2338 / .2121`，逼近原论文 `.2352`）。
- **极端稀疏鲁棒性与适用边界（`Grocery_sp80`，丢弃 80% 训练边，3 seeds）**：耦合版 `GFormer` 取得全局最优 **`HR@20 = .3648 ± .0039 / NDCG@20 = .1640 ± .0012`**（显著超越 `LightGCN` `.3468`, $p=0.030$ 与 `SimGCL` `.3229`, $p=0.021$）；`GFormer-DA` 为 `.3433 / .1567`，表明极度破碎图上全局锚点桥接具有独特价值。
- **RQ6 理性注意力去噪诊断（`Grocery_noise20`）**：旧默认配置下 `sampler.pnn` 范数归零（`1.0000 vs 1.0000`, $p=1.0$）；修复版 `GFormer`（`1.0228 vs 0.9069`, $p=6.11\times 10^{-226}$）与 `GFormer-DA`（`1.0155 vs 0.9367`, $p=5.68\times 10^{-70}$）均证实真实交互边获得显著高于虚假噪声边的注意力权重。

完整逐次实验数据见 `results_clean.csv`、`results_allrank_5seed.csv` 与 `results_all.csv`。
