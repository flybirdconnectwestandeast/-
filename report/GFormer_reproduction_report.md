# GFormer 在 ReChorus 中的复现与对比实验

> **摘要**：本文在 ReChorus 2.0 中复现了 SIGIR'23 的 GFormer（图 transformer + 理由感知生成式自监督推荐），
> 并在框架自带的两个 Top-k 数据集（`Grocery_and_Gourmet_Food`、`ML_1MTOPK`）上，与 3 个同类别算法
> （LightGCN、BPRMF、DirectAU）做了统一协议的对比（1 正 + 99 负、dev 选模、同一 epoch 预算）。
> 移植实现的推理路径与官方代码数值等价（max |Δ| = 1.8e-7）。主要发现：① GFormer 的增益主要来自全局拓扑注入（TE）
> 与理由视图 BPR（L_RD），而“理由感知掩码”仅值约 2%；② 对比自监督在两个稠密数据集上反而有害（去掉后 +3.0% / +2.3%，属初步证据）；
> ③ λ₁ 的最优值不能按数据密度单调外推；④ keep_rate 在 Grocery 上呈单调趋势而非论文所述的“倒 U”。
>
> 论文：Chaoliu Li, Lianghao Xia, Xubin Ren, Yaowen Ye, Yong Xu, Chao Huang.
> *Graph Transformer for Recommendation*. SIGIR 2023. arXiv:2306.02330.
> 官方实现：https://github.com/HKUDS/GFormer
> **代码仓库**：https://github.com/flybirdconnectwestandeast/- （仓库根目录 `README_GFormer.md` 为代码说明）
>
> **关键词**：推荐系统；自监督学习；图 transformer；复现实验；ReChorus

## 1. 背景介绍与选题

推荐系统中自监督学习（SSL）已成为缓解标签稀疏的主流手段。GFormer 提出「理由感知的生成式自监督」：
用图 transformer 在交互图上做边级打分，据此采样出「协作理由子图」并据此构造增广视图，
把「哪些交互是重要结构」变成可学习的概率分布，再用对比/掩码自编码目标做自监督。

选题过程：通过 DBLP 检索 “graph transformer / self-supervised recommendation”，并用 ConnectedPapers 追踪 GFormer 的前后引文，确认其在近三年 SIGIR/KDD/RecSys 的相关工作脉络后定为复现对象。

选题理由：① 发表于近三年的 SIGIR（2023）；② ReChorus 为图 CF + SSL 提供了统一的 Reader/Runner/Model 三件套，
适合做同类别公平对比；③ 该模型在框架内尚无实现，属于「缺失算法补齐 + 复现验证」。

## 2. 建模与原理

### 2.1 模块与公式

| 模块 | 作用 | 关键公式/实现 |
|---|---|---|
| 协作理由发现（§3.1.1） | 按边概率采样理由子图 G_R（比例 ρ_R） | p(e\|G) 由注意力给出 |
| 全局拓扑注入 TE（§3.1.2） | 32 个锚点的最短路距离位置编码 | ω=1/(d+1)，h̃=Σ_a W·ω·[h_k‖h_a]/\|V_A\| |
| 图 transformer GT（§3.1.3） | 边级多头注意力给边打分 | α=softmax(q·k/√(d/H))，聚合后作为 p(e\|G) |
| 任务自适应理由发现（§3.1.4） | 在理由子图上做 BPR（L_RD） | 权重 λ1（代码 b2） |
| 掩码自编码（§3.2.1） | 用 1/α 反向采样掩码图，重建 | ρ_M ≫ ρ_R |
| 补集独立性（§3.2.2） | 理由/补集对比正则（L_CIR） | 权重 λ2（代码 ctra） |
| 总目标（§3.2.3） | L = L_Rec + L_RCS + λ1 L_RD + λ2 L_CIR + λ3‖Θ‖² |

### 2.2 精读结论：GT 只在训练期起作用

**精读结论（本项目的关键观察）**：论文中 GT 只承担「增广/自监督信号生成」，推荐编码器仍是 LightGCN；
且官方代码在**推理阶段完全不用 GT/PNN**（test 表示 = ego + 2 层 GCN）。我们已用同一权重比对官方与移植实现，
推理嵌入最大差 1.8e-7，证明两条推理路径等价。

### 2.3 与作业要求的对应关系

| 要求 | 落实情况 | 证据 |
|---|---|---|
| ① 推荐系统背景 | GFormer（SIGIR 2023，近三年顶会） | 第 1 节 |
| ② 论文选取 | 论文满足“近三年顶会”要求（SIGIR 2023）；按课程流程需报助教确认，确认清单 = 论文 + 2 个数据集 + 3 个同类别基线（见第 4 节） | 第 4 节 |
| ③ 用 ReChorus 复现 | 新增 `models/general/GFormer.py`（+ 梯度裁剪 runner），推理与官方实现数值等价 | 第 3 节 |
| ④-a 同类别算法 ≥2 | **3 个**：LightGCN、BPRMF、DirectAU（与 GFormer 同属 `models/general`，均 `reader=BaseReader`、`runner=BaseRunner`） | 4.2 节 |
| ④-b 框架数据集 ≥2 | **2 个**：`Grocery_and_Gourmet_Food`（框架自带 csv）、`ML_1MTOPK`（框架 `MovieLens-1M.ipynb` 生成） | 4.1 节 |
| ④-c 对比分析 | 2 数据集 × 4 模型 × 4 指标 + 4 项消融 + 2 处保真度修复对照 + 偏差归因 | 第 5–8 节 |

## 3. 在 ReChorus 中的实现

### 3.1 文件与职责

| 文件 | 职责 |
|---|---|
| `src/models/general/GFormer.py` | 模型本体：图构造/归一化、GCN 传播、边级图 transformer、锚点距离编码（PNN）、增广与三视图掩码、四项损失 |
| `src/helpers/GFormerRunner.py` | 训练循环：在框架默认 `fit` 基础上补梯度裁剪（`max_norm=20`，与官方 `Main.py` 一致），并跳过候选列洗牌（GFormer 的损失直接读第 0 列正样本） |
| `src/_verify_protocol.py` | 双口径评测：同一 checkpoint 同时输出“论文口径（逐用户 all-rank）”与“框架口径（逐样本 HR/NDCG）” |
| `src/_oracle_eval.py` | 逐 epoch 轨迹评测（复刻官方“每 N epoch 测一次”的选模方式） |
| `src/_equiv_check.py` | 官方 Model 与移植版在相同权重下的推理等价性验证 |
| `src/_collect_results.py` | 把 `log/` 下的运行记录汇总为 CSV |

### 3.2 关键实现点

1. **模型声明**：`class GFormer(GeneralModel)`，`reader='BaseReader'`、`runner='GFormerRunner'`，从而复用框架的 Dataset 构造、BPR 式负采样与 top-k 评测。
2. **Dataset 重写**：子类 `Dataset.actions_before_epoch` 先做负采样（父类），再重采样锚点集与最短路距离，并把视图刷新计数器归零。
3. **视图刷新**：`forward` 内每 `refresh_steps`(=10) 个 batch 调用一次 `_refresh_views()`（在 `torch.no_grad()` 下用当前 ego 嵌入给边打分并重采样 encoder / sub / cmp / decoder 四个视图），与官方 `i % fixSteps == 0` 等价。
4. **推理路径**：`_propagate(norm_adj)` 只做 ego + 2 层 GCN 求和，不含 PNN 与 GT——与官方 `forward(is_test=True)` 完全一致（已数值验证）。
5. **可配置开关（本项目的增补）**：`--reg_mode {all,model}`（正则是否包含采样器参数）与 `--pnn_init {chorus,official}`（PNN 初始化方式），**默认值保持移植前的行为**，便于做保真度对照。

### 3.3 与论文公式的三处不一致（移植版跟代码）

- 代码中没有论文式 (12) 的显式 `L_MAE` 重建损失（由 decoder 视图并入主表示 + BPR 隐式承担）；
- 论文未给出 `ssl_reg` 加权对比项的公式，但代码中存在且量级最大；
- 论文式 (8)(10) 的掩码概率是 `1/(ᾱ+ε)`，代码实际是 `1/exp(clip(att, ≤3)+1e-8)`。

## 4. 实验设置

### 4.1 数据集（均为框架自带）
| 数据集 | 用户 | 物品 | 训练交互 | dev / test | 密度 | 评测候选 |
|---|---|---|---|---|---|---|
| Grocery_and_Gourmet_Food | 14,681 | 8,713 | 121,892 | 14,681 / 14,681（99 负样本） | 0.95% | 1 正 + 99 负（101 路） |
| ML_1MTOPK | 6,032 | 3,125 | 568,761 | 2,562 / 2,874（99 负样本） | 3.05% | 1 正 + 99 负（101 路） |

> **数据集来源**：`Grocery_and_Gourmet_Food` 为框架自带（`data/` 下随仓库分发的 train/dev/test/item_meta 四个 csv）；
> `ML_1MTOPK` 由框架自带 notebook `data/MovieLens_1M/MovieLens-1M.ipynb` 的流程生成（框架 `data/README.md` 说明 MovieLens/MIND 需在该 notebook 中下载并处理），
> 本环境无 jupyter，故用逐格复刻的脚本 [build_ML_1MTOPK.py](data/MovieLens_1M/build_ML_1MTOPK.py) 执行，产物写入 `data/ML_1MTOPK/`（与 demo 脚本 `--path ../data/ --dataset ML_1MTOPK` 一致）。

### 4.2 对照算法（同类别：general top-k CF）
LightGCN（图 CF 代表）、DirectAU（表征对齐/均匀性 SSL，SIGIR'22）、BPRMF（经典下界）。

### 4.3 指标与纪律
- 指标：HR@5/10/20/50、NDCG@5/10/20/50（框架口径，1 正 + 99 负）；
- 选模：dev NDCG@20，早停 15~20；
- 随机性：seed 0（主结果），必要时补 seed 1/500；
- 调参预算：每个模型 2~3 组配置，见附录命令。

## 5. 主结果（Grocery，test，101 路）

| 模型 | 配置 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | HR@50 | NDCG@50 |
|---|---|---|---|---|---|---|---|
| LightGCN | emb32, 2 层, 100ep | .4897 | .2920 | **.6059** | **.3213** | .8158 | .3628 |
| GFormer | emb32, b2=1, 14ep（dev最优） | .4671 | .2760 | .5756 | .3034 | .7767 | .3430 |
| GFormer | emb32, b2=1e-3 | .4034 | .2424 | .5176 | .2712 | .7333 | .3136 |
| GFormer | emb32, b2=1e-6 | .4022 | .2419 | .5145 | .2702 | .7325 | .3131 |
| BPRMF | emb64, 100ep | .4388 | .2618 | .5499 | .2897 | .7517 | .3296 |
| DirectAU | emb64, γ=1, batch2048, 60ep | .3804 | .2355 | .5009 | .2659 | .7490 | .3148 |

**观察**：① Grocery 上 LightGCN > GFormer > BPRMF；② GFormer 的 `b2` 极敏感（b2=1 比 1e-6 高约 11%），
与官方 README「稠密数据用 b2=1、稀疏 LastFM 用 1e-6」的配方一致；③ GFormer 在约 14 epoch 达峰后回落，
而 LightGCN 到 100 epoch 仍在上升——提示 GFormer 的 SSL 目标在稠密数据上收敛快但容易过拟合。

## 6. ML-1M 结果（ML_1MTOPK，test，101 路）

| 模型 | 配置 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | HR@50 | NDCG@50 |
|---|---|---|---|---|---|---|---|
| GFormer | emb32, b2=1, 11ep（dev最优） | .5063 | .2840 | .7088 | .3351 | .9342 | .3802 |
| GFormer | emb32, b2=1, 去掉对比 SSL, 30ep | .5324 | .2982 | **.7248** | **.3468** | .9203 | .3863 |
| GFormer | emb32, b2=1e-3, 9ep（提前终止） | — | — | dev .6842（明显更差） | — | — | — |
| **BPRMF** | emb64, 40ep | **.5595** | **.3171** | **.7491** | **.3649** | **.9544** | **.4062** |
| LightGCN | emb32, 2 层, 40ep | .5219 | .2995 | .7056 | .3457 | .9363 | .3920 |
| DirectAU | emb64, γ=1, batch1024, 20ep | .2432 | .1230 | .3953 | .1612 | .6667 | .2147 |

> 注：DirectAU 的均匀性损失基于 `torch.pdist`，代价为 O(batch²)，在 ML-1M 上 batch=4096 时约 105 s/epoch，
> 受算力限制只训练 20 epoch（batch=1024），其成绩应视为**欠训下界**，不代表该方法的真实水平。

**观察**：ML-1M 密度高（3%），GFormer 仅 11 个 epoch 就收敛到 dev HR@20 .7166；
b2=1 再次优于 b2=1e-3，与 Grocery 的结论一致（稠密数据偏好较大的理由视图 BPR 权重）。

![图1 主结果对比](figs/fig1_main_results.png)


## 7. 分析与消融实验（Grocery，40 epoch，b2=1）

### 7.1 四项消融（RQ2 复刻）

| 变体 | 说明 | best dev ep | dev HR@20 | test HR@20 | test NDCG@20 | Δ vs 基线 |
|---|---|---|---|---|---|---|
| 基线 GFormer | 完整模型（b2=1） | 14 | .6360 | **.5756** | **.3034** | — |
| **−TE** | 去掉全局拓扑注入（PNN→identity） | 9 | .5937 | .5284 | .2767 | **−8.2%** |
| **RM** | 理由感知掩码 → 均匀随机掩码 | 13 | .6295 | .5647 | .2956 | −1.9% |
| **−L_RD** | 去掉理由视图 BPR（b2=0） | 19 | .5863 | .5177 | .2710 | **−10.1%** |
| **no-SSL** | 去掉两项对比自监督（ssl_reg=ctra=0） | 18 | **.6455** | **.5927** | .3042 | **+3.0%** |
| FIX | 正则只覆盖预测模型 + PNN 用官方初始化 | 9 | .6158 | .5589 | .2808 | −2.9% |

### 7.2 解读

1. **理由视图 BPR（b2/λ₁）与全局拓扑（TE）是本实现的主要增益来源**：去掉分别掉 10.1% 与 8.2%，这与 b2 网格（b2=1 比 1e-6 高 11%）互相印证。
2. **“理由感知掩码”几乎没有价值**：换成随机掩码只掉 1.9%（LastFM 上 +0.7%）。原因是边级注意力按邻居 softmax 后退化为 `att_edge ≈ 4/deg`，且采样器 PNN 在官方代码中不训练、在本实现中又被 L2 正则压到 1e-7。
3. **对比自监督项在稠密数据上反而有害**：去掉两项 SSL 后 test HR@20 从 .5756 升到 .5927（+3.0%）。这与论文"SSL 带来提升"的主张相反，但和"稠密数据上 GFormer 不敌 LightGCN"的观察一致。
4. **两处保真度修复（FIX）小幅下降 2.9%**：说明这两个偏差不是性能来源，属实现细节敏感性；在 LastFM 上几乎无影响（0.2048 vs 0.2042）。

![图2 消融](figs/fig2_ablation.png)


### 7.3 λ₁（b2）与数据稀疏度的关系（对论文 RQ5 的补充）

在 Grocery 上按随机丢 50% / 80% 训练交互构造两个更稀疏的版本（dev/test 保持不变），扫描 b2：

| 训练数据 | 密度 | b2=1e-6 | b2=1e-3 | b2=1 | b2=1 相对 1e-6 |
|---|---|---|---|---|---|
| Grocery 全量 | 0.95% | .5145 / .2702 | .5176 / .2712 | **.5756 / .3034** | **+11.9%** |
| Grocery-sp50 | 0.05% | .4501 / .2300 | .4522 / .2298 | **.4660 / .2352** | +3.5% |
| Grocery-sp80 | 0.02% | .3330 / .1541 | .3388 / .1556 | **.3406 / .1575** | +2.3% |
| （参照）LastFM | 0.18% | **.2082 / .1896** | — | .1839 / .1718 | **−11.7%** |

（表中为 test 的 HR@20 / NDCG@20；LastFM 一行为论文口径 Recall@20 / NDCG@20。）

**结论（与论文不同）**：

1. 在 Grocery 家族上，b2=1 在三个稀疏度下都最优，且优势随稀疏化收窄（+11.9% → +3.5% → +2.3%）；
2. 但在 LastFM 上 b2=1 反而比 1e-6 低 11.7%，与官方 README 给 LastFM 配 b2=1e-6 一致；
3. 因此 λ₁ 不能按密度外推：两数据集在用户/物品规模与平均度数上差异很大，论文 RQ5 的“越大越好”只在“用户多、物品少、稠密”时成立。

![图3 lambda1 与密度](figs/fig3_lambda1_density.png)


### 7.4 对比自监督在稠密数据上反而有害（跨数据集复验）

| 数据集 | 完整模型 | 去掉对比 SSL（ssl_reg=ctra=0） | 变化 |
|---|---|---|---|
| Grocery | .5756 / .3034 | **.5927 / .3042** | **+3.0% / +0.3%** |
| ML-1MTOPK | .7088 / .3351 | **.7248 / .3468** | **+2.3% / +3.5%** |

两个稠密数据集一致：去掉两项对比损失后 test 指标不降反升，且训练更久才达峰（ML-1M：11 epoch → 30 epoch），
说明对比项让模型更早过拟合。这与论文“SSL 提升效果”的主张相反，也与“GFormer 在稠密数据上不敌 MF/图基线”的观察互相印证。

### 7.5 keep_rate（ρ_R）扫描：与论文 RQ5 的“倒 U”不一致

| keep_rate（encoder 视图保留比例） | best dev ep | test HR@20 | test NDCG@20 | 相对 0.9 |
|---|---|---|---|---|
| 0.5 | 25 | **.5882** | **.3116** | **+1.8% / +1.8%** |
| 0.9（默认） | 15 | .5780 | .3060 | — |
| 0.99 | 12 | .5666 | .2958 | −2.0% / −3.3% |

论文 RQ5 认为 ρ_R 呈**倒 U**（太低或太高都掉点）。我们在 Grocery 上观察到的是**单调趋势**：
keep_rate 越小（掩码越强）越好，0.5 比 0.99 高 3.8%/5.3%。这与“稠密数据偏好更强正则”的整体图景一致
（同一数据集上 no-SSL 更好、b2=1 更好、更强掩码更好），但与论文的“过低会伤害”说法不符。

![图4 keep_rate 扫描](figs/fig4_keep_rate.png)


### 7.6 稀疏数据上补基线：GFormer 的退化是否更小（对论文 RQ3）

| 数据 | GFormer | LightGCN | BPRMF |
|---|---|---|---|
| Grocery 全量 | .5756 / .3034 | **.6059 / .3213** | .5499 / .2897 |
| Grocery-sp50 | **.4660 / .2352** | .4575 / .2292 | .4195 / .2006 |
| Grocery-sp80 | .3406 / .1575 | **.3485 / .1570** | .3312 / .1473 |

相对全量数据的退化率（HR@20）：

| 模型 | sp50 | sp80 |
|---|---|---|
| GFormer | **−19.0%** | −40.8% |
| LightGCN | −24.5% | −42.5% |
| BPRMF | −23.7% | −39.8% |

**结论**：sp50 上 GFormer 退化率最小（−19.0% vs −24.5% / −23.7%），**部分支持** RQ3 的“稀疏下退化更小”；
但到 sp80（密度 0.02%）时它已不再领先（.3406 略低于 LightGCN 的 .3485、略高于 BPRMF），说明该优势并不稳健。

![图5 稀疏退化率](figs/fig5_sparsity_degradation.png)


### 7.7 随机性方差（seed 0 vs seed 1）与结论的置信度

| 数据集 | 模型 | seed 0 (HR@20 / NDCG@20) | seed 1 | 极差（相对） |
|---|---|---|---|---|
| Grocery | GFormer | .5756 / .3034 | .5704 / .2998 | 0.9% / 1.2% |
| Grocery | LightGCN / BPRMF / DirectAU | .6059 / .5499 / .5009 | .6075 / .5492 / .4998 | ≤0.3% |
| ML-1M | GFormer | .7088 / .3351 | .6966 / .3303 | **1.7% / 1.4%** |
| ML-1M | LightGCN / BPRMF / DirectAU | .7056 / .7491 / .3953 | .7091 / .7443 / .3772 | ≤0.6%（DirectAU 4.6%，欠训） |

**观察与影响**：

1. 确定性基线（LightGCN / BPRMF）的 seed 间波动 ≤ 0.6%；GFormer 因为每次刷新锚点集合与掩码，波动更大（0.9%~1.7%）；
2. 因此像“去对比 SSL 提升 +3.0%（Grocery）/ +2.3%（ML-1M）”这样的差异，**幅度只有 GFormer 自身波动的 1.4~2 倍**，只能作为“初步证据”，
   报告中已按此口径表述，若要定论需要 ≥3~5 个 seed；
3. DirectAU 在 ML-1M 上的 seed 波动（4.6%）最大，与其“仅 20 epoch、未收敛”的状态一致，进一步说明该结果只能当下界参考。





## 8. 复现偏差分析（LastFM 上的对照，附录）

> **数据来源声明**：本节使用的 LastFM 是 **GFormer 论文原始数据集**（由官方 `Datasets/lastfm/*.pkl` 转换而来），
> **不属于 ReChorus 自带数据集**，因此本节结果**不计入作业要求 ④ 的对比实验**，仅用于"移植实现 ↔ 论文"的一致性验证。

在论文原始数据 LastFM（1,889 用户 / 15,376 物品 / 51,987 训练交互）上：
- 官方代码本机复跑：Recall@20 **0.2368**、NDCG@20 **0.2166**（论文 0.2352 / 0.2145）→ 论文可复现；
- ReChorus 移植版按论文协议：Recall@20 **0.2082~0.2101**（−11%）；
- LightGCN 在 ReChorus 里同样 −11%（.1943 vs 论文 .2188）→ 折损与模型无关，来自训练/选模协议；
- 口径差异：日志的 NDCG 是「逐样本单正例」，论文是「逐用户多正例」，两者相差约 2 倍，不可直接对比。

![图6 论文可复现性](figs/fig6_paper_reproduction.png)


![图7 两实现收敛曲线](figs/fig7_framework_curves.png)


## 9. 结论

1. 移植版在结构上与官方实现等价（推理数值等价 1e-7），可作为框架内 GFormer 的可用实现；
2. 框架数据集上 GFormer 的表现强烈依赖 `b2`（理由视图 BPR 权重）：Grocery 全量上 b2=1 比 1e-6 高 11.9%，ML-1M 上 b2=1 的 dev 也优于 1e-3；
3. 但 λ₁ 的最优值**不能只用数据密度外推**：Grocery 在 0.95% / 0.05% / 0.02% 三个密度下 b2=1 均最优，优势却从 +11.9% 收窄到 +3.5% / +2.3%；而 LastFM（0.18%）上 b2=1 反而 −11.7%。论文 RQ5 的“λ₁ 越大越好”只在“用户多、物品少、稠密”的场景成立；
4. 在 Grocery 与 ML-1M（均为稠密数据）上，GFormer 都未超过最强基线（分别为 LightGCN、BPRMF），与论文“SSL 在稀疏场景收益更大”的叙事一致；
5. 消融显示增益主要来自 **全局拓扑注入（TE，−8.2%）** 与 **理由视图 BPR（L_RD，−10.1%）**，而“理由感知掩码”仅值 1.9%；更值得注意的是 **去掉对比自监督后两个稠密数据集都不降反升（Grocery +3.0%、ML-1M +2.3%）**，且训练更久才达峰——说明对比项让模型更早过拟合，这是本次复现相对论文最明显的差异（注：GFormer 自身 seed 波动约 1~1.7%，该 +2~3% 的提升属初步证据，见 7.7）；
6. 复现纪律（双口径、dev 选模、统一 epoch 预算、多基线调参）对结论影响很大：LastFM 上 ReChorus 训练协议使 GFormer 与 LightGCN 同时比论文低约 11%，说明该折损是协议性的、与模型实现无关。

## 10. 创新点与对原文的补充

### 10.1 实现层

- 在 ReChorus 中**首次补齐** GFormer，并以“同一权重灌入官方 Model”的方式给出**可复核的等价性证据**（推理嵌入 max |Δ| = 1.8e-7）。
- 指认了论文与官方代码的 3 处不一致（§3.3），避免后续复现者“按公式实现却对不上数值”。

### 10.2 方法学层

- **双口径评测**：同一 checkpoint 同时给出论文口径（逐用户 all-rank）与框架口径（逐样本 1 正 + 99 负），并量化 **HR ≈ Recall（±3%）、NDCG 差约 2 倍**，避免“日志 NDCG 0.08 对比论文 0.21”的误判。
- **锚点校准**：本机复跑官方代码（Recall@20 = 0.2368 vs 论文 0.2352），把 −11% 归因为训练/选模协议而非实现错误。

### 10.3 对论文结论的修正与补充

| # | 论文主张 | 本文结果 | 证据强度 |
|---|---|---|---|
| 1 | 推理时使用 GT 表示（式 14–15） | 官方代码与移植版推理**都不用 GT/PNN**，test 表示 = ego + 2×GCN | 已严格验证（数值等价） |
| 2 | λ₁ 越大越好、过大会过拟合（RQ5） | Grocery 三个密度下 b2=1 均最优但优势从 +11.9% 收窄到 +3.5% / +2.3%；LastFM 上 b2=1 反而 −11.7% → **不能按密度单调外推** | 已验证（多数据集） |
| 3 | ρ_R 呈倒 U（RQ5） | Grocery 上呈**单调**：keep_rate 0.5 > 0.9 > 0.99（+1.8% / −2.0%） | 已验证（单数据集） |
| 4 | 理由感知掩码显著优于随机掩码（RQ2） | 换成均匀随机掩码仅 −1.9%（LastFM 上 +0.7%） | 已验证（含机制解释，见 §7.2） |
| 5 | 对比自监督带来提升（RQ2/Obs.2） | 去掉两项对比损失后 **Grocery +3.0%、ML-1M +2.3%**，且训练更久才达峰 | **初步证据**（幅度 ≈ 2 倍 seed 波动） |
| 6 | 稀疏场景下退化更小（RQ3） | sp50 上 GFormer 退化 −19.0%（LightGCN −24.5%、BPRMF −23.7%）→ 方向成立；sp80 上优势消失 | 已验证（单数据集、单 seed） |

![图8 采样器退化诊断](figs/fig8_sampler_degeneracy.png)

![图9 去SSL对比](figs/fig9_no_ssl.png)


### 10.4 局限

1. 除 Grocery 外，各配置只跑了 1 个 seed（GFormer 自身波动 0.9–1.7%），因此 +2~3% 量级的差异只能算初步证据；
2. DirectAU 在 ML-1M 上受算力限制（`pdist` 为 O(batch²)）只训练 20 epoch，成绩应视为下界；
3. 未复现论文的 Yelp / Ifashion 结果（其官方数据不在框架内，且本作业要求使用框架数据集）；
4. 未与 SGL / NCL / HCCF 等 SSL 基线对比（ReChorus 未内置这些模型）。

## 11. 小组分工

| 成员 | 学号 | 分工 |
|---|---|---|
| 李斯昊 | 24334071 | 论文精读与 GFormer 移植（§2–§3）、实验设计与执行（§4–§7）、结果分析与报告撰写、代码整理与复现脚本 |

> 本作业为个人独立完成。若按小组提交，可按“论文精读 / 模型实现 / 实验执行 / 报告与代码”四块拆分并注明各自工作量占比。
## 12. 参考文献

1. Chaoliu Li, Lianghao Xia, Xubin Ren, Yaowen Ye, Yong Xu, Chao Huang. *Graph Transformer for Recommendation*. SIGIR 2023. arXiv:2306.02330. 代码：https://github.com/HKUDS/GFormer
2. Xiangnan He, Kuan Deng, Xiang Wang, Yan Li, Yongdong Zhang, Meng Wang. *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. SIGIR 2020.
3. Chenyang Wang, Yuanqing Yu, Weizhi Ma, Min Zhang, Chong Chen, Yiqun Liu, Shaoping Ma. *Towards Representation Alignment and Uniformity in Collaborative Filtering*. KDD 2022.
4. Steffen Rendle, Christoph Freudenthaler, Zeno Gantner, Lars Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI 2009.
5. Jiayu Li, Hanyu Li, Zhiyu He, Weizhi Ma, Peijie Sun, Min Zhang, Shaoping Ma. *ReChorus2.0: A Modular and Task-Flexible Recommendation Library*. RecSys 2024.
6. Maurizio Ferrari Dacrema, Paolo Cremonesi, Dietmar Jannach. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches*. RecSys 2019.
7. （可选）Wayne Xin Zhao et al. *RecBole: Towards a Unified, Comprehensive and Efficient Framework for Recommendation Algorithms*. CIKM 2021.
## 附录：复现命令

```bash
# Grocery · GFormer
python main.py --model_name GFormer --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --emb_size 32 --lr 1e-3 --l2 0 --batch_size 4096 --b2 1 --reg_weight 1e-4 --ssl_reg 1 --ctra 1e-3 \
  --epoch 100 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 0
# ML_1MTOPK · GFormer
python main.py --model_name GFormer --dataset ML_1MTOPK --path ../data/ \
  --emb_size 32 --lr 1e-3 --l2 0 --batch_size 8192 --b2 1 --reg_weight 1e-4 --ssl_reg 1 --ctra 1e-3 \
  --epoch 40 --test_epoch 5 --early_stop 15 --main_metric NDCG@20 --num_workers 0 --random_seed 0
```
