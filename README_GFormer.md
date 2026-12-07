# GFormer 复现（ReChorus 课程作业）

本仓库在 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus) 基础上，复现了 SIGIR 2023 论文
**Graph Transformer for Recommendation (GFormer)**，并在框架自带的两个数据集上与 3 个同类别算法做了统一协议的对比。

> 报告：[report/GFormer_reproduction_report.md](report/GFormer_reproduction_report.md) ｜ PDF 版：[report/GFormer_reproduction_report.pdf](report/GFormer_reproduction_report.pdf)
> 图：`report/figs/`（**9 张**，由 [report/make_figures.py](report/make_figures.py) 从实测数值生成，可重跑）
> 生成 PDF（13 页，含页脚页码）：
> ```bash
> cd report
> python md2html.py GFormer_reproduction_report.md _report.html
> "C:/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu \
>   --no-pdf-header-footer --virtual-time-budget=15000 \
>   --print-to-pdf="_raw.pdf" "file:///<abs>/report/_report.html"
> python stamp_footer.py _raw.pdf GFormer_reproduction_report.pdf   # 页脚：标题 + 第 X 页 / 共 N 页
> ```

## 1. 环境

- Python 3.10，PyTorch 2.7.1+cu118，numpy 2.2.6，scipy 1.15.3，networkx 3.4.2（Windows 11 + RTX 4060 Laptop 8GB）
- 安装依赖：`pip install -r requirements.txt`（与原框架一致）

## 2. 新增/修改的文件

| 文件 | 说明 |
|---|---|
| `src/models/general/GFormer.py` | **GFormer 模型本体**（移植自 HKUDS/GFormer）；含 `--reg_mode`、`--pnn_init` 两个可配置开关（默认保持移植前行为） |
| `src/helpers/GFormerRunner.py` | 训练循环：补梯度裁剪（max_norm=20），跳过候选列洗牌 |
| `src/models/general/GFormerAblation.py` | 消融变体：`GFormerNoPNN`（去 TE）、`GFormerRandomMask`（随机掩码） |
| `src/models/general/GFormerNoPNN.py`、`GFormerRandomMask.py` | 上述变体的模块入口（供 `--model_name` 使用） |
| `src/models/general/GFormerRegFix.py`、`GFormerOfficialInit.py` | 保真度诊断变体（正则范围 / PNN 初始化） |
| `src/_verify_protocol.py` | 双口径评测：论文口径（逐用户 all-rank）+ 框架口径（逐样本 HR/NDCG） |
| `src/_oracle_eval.py` | 逐 epoch 轨迹评测 |
| `src/_equiv_check.py` | 官方 Model 与移植版在相同权重下的推理等价性验证 |
| `src/_collect_results.py` | 汇总 `log/` 下的运行记录为 CSV |
| `src/_make_sparse.py` | 构造稀疏化的 Grocery 数据集（sp50 / sp80） |
| `data/MovieLens_1M/build_ML_1MTOPK.py` | 用框架 notebook 的流程生成 `ML_1MTOPK` 数据集 |
| `report/run_followups.ps1` | keep_rate / 稀疏基线 / seed=1 三组补充实验的脚本 |

## 3. 数据准备

1. **Grocery_and_Gourmet_Food**：仓库自带（`data/Grocery_and_Gourmet_Food/{train,dev,test,item_meta}.csv`），无需处理。
2. **ML_1MTOPK**：运行 `data/MovieLens_1M/MovieLens-1M.ipynb`（需先下载 ml-1m）；无 jupyter 时可执行等价脚本：

   ```bash
   cd data/MovieLens_1M
   python build_ML_1MTOPK.py    # 输出到 data/ML_1MTOPK/
   ```

3. **稀疏版本**（可选，用于 7.3 节的稀疏度研究）：`python src/_make_sparse.py`

## 4. 复现命令

```bash
cd src

# 主实验：GFormer on Grocery（约 3 分钟/epoch，100 epoch 约 10 分钟）
python main.py --model_name GFormer --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --emb_size 32 --lr 1e-3 --l2 0 --batch_size 4096 --b2 1 --reg_weight 1e-4 --ssl_reg 1 --ctra 1e-3 \
  --epoch 100 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 0

# 主实验：GFormer on ML-1MTOPK（约 30 秒/epoch）
python main.py --model_name GFormer --dataset ML_1MTOPK --path ../data/ \
  --emb_size 32 --lr 1e-3 --l2 0 --batch_size 8192 --b2 1 --reg_weight 1e-4 --ssl_reg 1 --ctra 1e-3 \
  --epoch 40 --test_epoch 5 --early_stop 15 --main_metric NDCG@20 --num_workers 0 --random_seed 0

# 基线（同协议）
python main.py --model_name LightGCN --dataset Grocery_and_Gourmet_Food --path ../data/ --emb_size 32 --n_layers 2 --lr 1e-3 --l2 0 --batch_size 4096 --epoch 100 --main_metric NDCG@20 --num_workers 0
python main.py --model_name BPRMF    --dataset Grocery_and_Gourmet_Food --path ../data/ --emb_size 64 --lr 1e-3 --l2 1e-6 --batch_size 4096 --epoch 100 --main_metric NDCG@20 --num_workers 0
python main.py --model_name DirectAU --dataset Grocery_and_Gourmet_Food --path ../data/ --emb_size 64 --gamma 1 --lr 1e-3 --l2 1e-6 --batch_size 2048 --epoch 60 --main_metric NDCG@20 --num_workers 0

# 双口径评测（论文口径 + 框架口径）
python _verify_protocol.py --model GFormer --dataset lastfm --path ../data/ --ckpt <path.pt>

# 汇总所有运行结果
python _collect_results.py ../log ../results_all.csv
```

## 5. 主要结果（test，1 正 + 99 负）

| 数据集 | GFormer | LightGCN | BPRMF | DirectAU |
|---|---|---|---|---|
| Grocery_and_Gourmet_Food（HR@20 / NDCG@20） | .5756 / .3034 | **.6059 / .3213** | .5499 / .2897 | .5009 / .2659 |
| ML_1MTOPK（HR@20 / NDCG@20） | .7088 / .3351 | .7056 / .3457 | **.7491 / .3649** | .3953 / .1612（欠训） |

完整结果与消融见 `results_all.csv` 与报告第 5–7 节。

## 7. 推送到 GitHub / Gitee（可选）

本仓库是 ReChorus 的克隆，`origin` 指向上游（无写权限）。推送前请先在**自己的账号**下建一个**空仓库**（不要勾 README），然后：

```powershell
# 一条命令完成：设置提交身份 -> 添加远端 mine -> 推送分支 gformer-coursework
.\scripts\setup_github.ps1 -RepoUrl https://github.com/<你的账号>/<仓库名>.git -UserName "你的名字" -UserEmail "你的邮箱"

# 只想看会执行什么：
.\scripts\setup_github.ps1 -RepoUrl https://github.com/<你的账号>/<仓库名>.git -DryRun
```

**认证方式（二选一）**

1. **HTTPS + Personal Access Token**（最简单）：GitHub → Settings → Developer settings → Personal access tokens → 勾 `repo`；
   推送提示 `Password` 时粘贴该 token（不是登录密码）。Git for Windows 自带的 Credential Manager 会缓存它。
2. **SSH**：

   ```powershell
   ssh-keygen -t ed25519 -C "你的邮箱"        # 一路回车，默认 ~/.ssh/id_ed25519
   Get-Content ~\.ssh\id_ed25519.pub          # 复制公钥到 GitHub -> Settings -> SSH keys
   git remote add mine git@github.com:<你的账号>/<仓库名>.git
   git push -u mine gformer-coursework
   ```

**Gitee**：把上面的 URL 换成 `https://gitee.com/<账号>/<仓库名>.git`，认证用「私人令牌」即可。

> 注意：不要把 token 写进任何被提交的文件；本仓库 `.gitignore` 已排除 `log/`、`*.pt`、`data/ML_1MTOPK/` 等大文件。
## 8. 说明

- `data/lastfm`、`data/ifashion`、`data/Yelp` 为 GFormer 论文原始数据（由官方 pkl 转换），仅用于附录的“与论文一致性验证”，**不是**框架自带数据集；
- `log/`、`model/`、`data/ML_1MTOPK/` 等大文件已在 `.gitignore` 中排除，按第 3 节命令可重新生成；
- 本仓库代码沿用 ReChorus 的 MIT 协议；GFormer 的算法实现参考 HKUDS/GFormer（MIT）。
