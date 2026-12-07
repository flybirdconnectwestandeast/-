# follow-up experiments: keep_rate sweep, sparse baselines, seed=1 replicates
# 用法：在本文件所在目录执行；可用 -Python 指定解释器（默认取 PATH 上的 python）
param([string]$Python = 'python')
$PY = $Python
Set-Location (Join-Path $PSScriptRoot '..\src')

function Run-Cfg($tag, $argsLine) {
  Write-Output "===== $tag ====="
  $cmd = "& `"$PY`" -u main.py $argsLine"
  Invoke-Expression $cmd 2>&1 | Out-Null
  $log = ($argsLine -split '--log_file ')[1].Split(' ')[0]
  Get-Content $log | Select-String -Pattern 'Best Iter|Test After Training' | ForEach-Object { $_.Line }
}

$g = '--model_name GFormer --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --emb_size 32 --lr 1e-3 --l2 0 --batch_size 4096 --b2 1 --reg_weight 1e-4 --ssl_reg 1 --ctra 1e-3 --epoch 40 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0'

# ---- A. keep_rate sweep (paper RQ5: inverted-U) ----
foreach ($kr in @('0.5','0.9','0.99')) {
  Run-Cfg "keep_rate=$kr" "$g --keep_rate $kr --random_seed 0 --log_file ../log/GFormer/kr_grocery_$kr.txt --model_path ../model/GFormer/kr_$kr.pt"
}

# ---- B. sparse-data baselines ----
foreach ($ds in @('Grocery_sp50','Grocery_sp80')) {
  foreach ($cfg in @(@{m='LightGCN'; a='--emb_size 32 --n_layers 2 --lr 1e-3 --l2 0'}, @{m='BPRMF'; a='--emb_size 64 --lr 1e-3 --l2 1e-6'})) {
    $tag = "$ds $($cfg.m)"
    Run-Cfg $tag "--model_name $($cfg.m) --dataset $ds --path ../data/ --gpu 0 $($cfg.a) --batch_size 4096 --epoch 40 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 0 --log_file ../log/Baselines/sp_$($ds)_$($cfg.m).txt --model_path ../model/$($cfg.m)_$($ds).pt"
  }
}

# ---- C. seed=1 replicates ----
Run-Cfg 'seed1 Grocery GFormer' "$g --keep_rate 0.9 --random_seed 1 --epoch 100 --log_file ../log/GFormer/s1_grocery_gformer.txt --model_path ../model/GFormer/s1_grocery_gformer.pt"
Run-Cfg 'seed1 Grocery LightGCN' '--model_name LightGCN --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --emb_size 32 --n_layers 2 --lr 1e-3 --l2 0 --batch_size 4096 --epoch 100 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 1 --log_file ../log/Baselines/s1_grocery_lightgcn.txt --model_path ../model/LightGCN_s1_grocery.pt'
Run-Cfg 'seed1 Grocery BPRMF' '--model_name BPRMF --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --emb_size 64 --lr 1e-3 --l2 1e-6 --batch_size 4096 --epoch 100 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 1 --log_file ../log/Baselines/s1_grocery_bprmf.txt --model_path ../model/BPRMF_s1_grocery.pt'
Run-Cfg 'seed1 Grocery DirectAU' '--model_name DirectAU --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --emb_size 64 --gamma 1 --lr 1e-3 --l2 1e-6 --batch_size 2048 --epoch 60 --test_epoch 10 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 1 --log_file ../log/Baselines/s1_grocery_directau.txt --model_path ../model/DirectAU_s1_grocery.pt'

$m = '--model_name GFormer --dataset ML_1MTOPK --path ../data/ --gpu 0 --emb_size 32 --lr 1e-3 --l2 0 --batch_size 8192 --b2 1 --reg_weight 1e-4 --ssl_reg 1 --ctra 1e-3 --epoch 40 --test_epoch 5 --early_stop 15 --main_metric NDCG@20 --num_workers 0'
Run-Cfg 'seed1 ML1M GFormer' "$m --random_seed 1 --log_file ../log/GFormer/s1_ml1m_gformer.txt --model_path ../model/GFormer/s1_ml1m_gformer.pt"
Run-Cfg 'seed1 ML1M LightGCN' '--model_name LightGCN --dataset ML_1MTOPK --path ../data/ --gpu 0 --emb_size 32 --n_layers 2 --lr 1e-3 --l2 0 --batch_size 8192 --epoch 40 --test_epoch 5 --early_stop 15 --main_metric NDCG@20 --num_workers 0 --random_seed 1 --log_file ../log/Baselines/s1_ml1m_lightgcn.txt --model_path ../model/LightGCN_s1_ml1m.pt'
Run-Cfg 'seed1 ML1M BPRMF' '--model_name BPRMF --dataset ML_1MTOPK --path ../data/ --gpu 0 --emb_size 64 --lr 1e-3 --l2 1e-6 --batch_size 8192 --epoch 40 --test_epoch 5 --early_stop 15 --main_metric NDCG@20 --num_workers 0 --random_seed 1 --log_file ../log/Baselines/s1_ml1m_bprmf.txt --model_path ../model/BPRMF_s1_ml1m.pt'
Run-Cfg 'seed1 ML1M DirectAU' '--model_name DirectAU --dataset ML_1MTOPK --path ../data/ --gpu 0 --emb_size 64 --gamma 1 --lr 1e-3 --l2 1e-6 --batch_size 1024 --epoch 20 --test_epoch 5 --early_stop 20 --main_metric NDCG@20 --num_workers 0 --random_seed 1 --log_file ../log/Baselines/s1_ml1m_directau.txt --model_path ../model/DirectAU_s1_ml1m.pt'

Write-Output '===== ALL FOLLOWUPS DONE ====='