# -*- coding: utf-8 -*-
"""Unified, resumable batch runner for the repaired GFormer experiments.

Phases:
  calib         : Dev-set hyperparameter calibration (seed=0, emb_size=32 fair protocol)
  main5         : 5-seed (0..4) fair main comparison (emb_size=32) on Grocery & ML_1MTOPK
                  across GFormer, SimGCL, BUIR, LightGCN, BPRMF, DirectAU
  allrank       : Full-catalog ranking (test_all=1) comparison on Grocery & ML_1MTOPK
  ablation      : Complete ablation study (Full, w/o SharePNN or LegacyCollapsed, -TE/NoPNN,
                  RM/RandomMask, -L_RD/b2=0, w/o Uniform-CL, True w/o SSL) on BOTH datasets
  robust_noise  : RQ3 Noise perturbation (10%, 20%, 30% spurious edges) across models
  robust_sparse : RQ3 Stratified sparsity (20%, 50%, 80% edge drop, >=1 edge/user) across models
  lastfm        : 1-indexed LastFM paper-dataset consistency verification (GFormer vs SimGCL vs LightGCN)
"""
import argparse
import os
import re
import subprocess
import sys
import time

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
LOG_ROOT = os.path.join(BASE_DIR, "log", "CleanExp")
MDL_ROOT = os.path.join(BASE_DIR, "model", "CleanExp")


def is_finished(log_path: str) -> bool:
    if not os.path.exists(log_path):
        return False
    raw = open(log_path, "rb").read()
    txt = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="ignore")
    return "Test After Training:" in txt


def extract_summary(log_path: str) -> str:
    raw = open(log_path, "rb").read()
    txt = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="ignore")
    ep = re.findall(r"Best Iter\(dev\)=\s*(\d+)", txt)
    dev = re.findall(r"Dev  After Training: \((.*?)\)", txt)
    tst = re.findall(r"Test After Training: \((.*?)\)", txt)
    ep_s = ep[-1] if ep else "?"
    dev_m = dict(kv.split(":") for kv in dev[-1].split(",") if ":" in kv) if dev else {}
    tst_m = dict(kv.split(":") for kv in tst[-1].split(",") if ":" in kv) if tst else {}
    return (f"best_ep={ep_s} | dev NDCG@20={dev_m.get('NDCG@20','?')} HR@20={dev_m.get('HR@20','?')} "
            f"| test NDCG@20={tst_m.get('NDCG@20','?')} HR@20={tst_m.get('HR@20','?')}")


def run_job(idx: int, total: int, phase: str, name: str, cli_args: list):
    log_dir = os.path.join(LOG_ROOT, phase)
    mdl_dir = os.path.join(MDL_ROOT, phase)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(mdl_dir, exist_ok=True)

    log_path = os.path.join(log_dir, f"{name}.txt")
    mdl_path = os.path.join(mdl_dir, f"{name}.pt")

    if is_finished(log_path):
        print(f"[{idx}/{total}] [SKIP-DONE] {name} -> {extract_summary(log_path)}", flush=True)
        return

    if os.path.exists(log_path):
        os.remove(log_path)

    cmd = [
        sys.executable, "main.py",
        "--path", "../data/",
        "--log_file", log_path,
        "--model_path", mdl_path,
        "--save_final_results", "0",
        "--buffer", "0",
        "--num_workers", "0",
        "--main_metric", "NDCG@20",
    ] + [str(x) for x in cli_args]

    t0 = time.time()
    print(f"[{idx}/{total}] [RUN] {name} ...", flush=True)
    proc = subprocess.run(cmd, cwd=SRC_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    dt = time.time() - t0
    if proc.returncode != 0 or not is_finished(log_path):
        err = proc.stderr.decode("utf-8", errors="ignore")[-600:]
        print(f"[{idx}/{total}] [FAIL] {name} ({dt:.1f}s) rc={proc.returncode}\n{err}", flush=True)
    else:
        print(f"[{idx}/{total}] [OK]   {name} ({dt:.1f}s) -> {extract_summary(log_path)}", flush=True)


def build_jobs(args):
    jobs = []
    ph = args.phase

    if ph == "calib":
        # 1. GFormer calibration on Grocery (emb_size=32, seed=0)
        for ssl in [0.05, 0.1, 0.3, 1.0]:
            for kr in [0.5, 0.7]:
                for spnn in [0, 1]:
                    if ssl in (0.3, 1.0) and spnn == 1:
                        continue
                    jobs.append((
                        f"cal_groc_gf_ssl{ssl}_kr{kr}_sp{spnn}_s0",
                        ["--model_name", "GFormer", "--dataset", "Grocery_and_Gourmet_Food",
                         "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                         "--batch_size", 4096, "--b2", 1.0, "--reg_weight", 1e-4,
                         "--ssl_reg", ssl, "--ctra", 1e-3, "--keep_rate", kr,
                         "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn,
                         "--epoch", 60, "--early_stop", 15, "--random_seed", 0]
                    ))
        # 2. GFormer calibration on ML_1MTOPK (emb_size=32, seed=0)
        for ssl, kr, spnn in [
            (0.02, 0.5, 1),
            (0.05, 0.5, 1),
            (0.05, 0.8, 1),
            (0.1, 0.5, 1),
            (0.05, 0.5, 0),
        ]:
            jobs.append((
                f"cal_ml1m_gf_ssl{ssl}_kr{kr}_sp{spnn}_s0",
                ["--model_name", "GFormer", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 8192, "--b2", 1.0, "--reg_weight", 1e-4,
                 "--ssl_reg", ssl, "--ctra", 1e-3, "--keep_rate", kr,
                 "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn,
                 "--epoch", 35, "--early_stop", 10, "--random_seed", 0]
            ))
        # 3. DirectAU calibration on Grocery & ML_1MTOPK (emb_size=32 fair capacity!)
        for g in [0.5, 1.0]:
            jobs.append((
                f"cal_groc_directau_g{g}_s0",
                ["--model_name", "DirectAU", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--gamma", g, "--lr", 1e-3, "--l2", 1e-6,
                 "--batch_size", 2048, "--epoch", 100, "--early_stop", 20, "--random_seed", 0]
            ))
        for g in [0.1, 0.2, 0.3]:
            jobs.append((
                f"cal_ml1m_directau_g{g}_s0",
                ["--model_name", "DirectAU", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--gamma", g, "--lr", 1e-3, "--l2", 1e-5,
                 "--batch_size", 2048, "--epoch", 50, "--early_stop", 12, "--random_seed", 0]
            ))
        # 4. SimGCL calibration on Grocery & ML_1MTOPK (emb_size=32, n_layers=2)
        for cl in [0.05, 0.2, 0.5]:
            jobs.append((
                f"cal_groc_simgcl_cl{cl}_s0",
                ["--model_name", "SimGCL", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--n_layers", 2, "--cl_rate", cl, "--eps", 0.1, "--tau", 0.2,
                 "--reg_weight", 1e-4, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 4096, "--epoch", 80, "--early_stop", 15, "--random_seed", 0]
            ))
            jobs.append((
                f"cal_ml1m_simgcl_cl{cl}_s0",
                ["--model_name", "SimGCL", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--n_layers", 2, "--cl_rate", cl, "--eps", 0.1, "--tau", 0.2,
                 "--reg_weight", 1e-4, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 8192, "--epoch", 50, "--early_stop", 12, "--random_seed", 0]
            ))

    elif ph == "main5":
        seeds = [0, 1, 2, 3, 4]
        for s in seeds:
            # --- Grocery (all emb_size=32, generous epoch limit so baselines converge naturally!) ---
            jobs.append((
                f"main_groc_gformer_s{s}",
                ["--model_name", "GFormer", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 4096, "--b2", args.gf_b2_groc, "--reg_weight", 1e-4,
                 "--ssl_reg", args.gf_ssl_groc, "--ctra", 1e-3, "--keep_rate", args.gf_kr_groc,
                 "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", args.gf_spnn_groc,
                 "--epoch", 80, "--early_stop", 20, "--random_seed", s]
            ))
            jobs.append((
                f"main_groc_simgcl_s{s}",
                ["--model_name", "SimGCL", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--n_layers", 2, "--cl_rate", args.simgcl_cl_groc,
                 "--eps", 0.1, "--tau", 0.2, "--reg_weight", 0.0, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 4096, "--epoch", 100, "--early_stop", 20, "--random_seed", s]
            ))
            jobs.append((
                f"main_groc_lightgcn_s{s}",
                ["--model_name", "LightGCN", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 4096, "--epoch", 250, "--early_stop", 25, "--random_seed", s]
            ))
            jobs.append((
                f"main_groc_bprmf_s{s}",
                ["--model_name", "BPRMF", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--lr", 1e-3, "--l2", 1e-6,
                 "--batch_size", 4096, "--epoch", 250, "--early_stop", 25, "--random_seed", s]
            ))
            jobs.append((
                f"main_groc_directau_s{s}",
                ["--model_name", "DirectAU", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--gamma", args.dau_g_groc, "--lr", 1e-3, "--l2", 1e-6,
                 "--batch_size", 2048, "--epoch", 100, "--early_stop", 20, "--random_seed", s]
            ))
            jobs.append((
                f"main_groc_buir_s{s}",
                ["--model_name", "BUIR", "--dataset", "Grocery_and_Gourmet_Food",
                 "--emb_size", 32, "--momentum", 0.995, "--lr", 1e-3, "--l2", 1e-6,
                 "--batch_size", 2048, "--epoch", 100, "--early_stop", 20, "--random_seed", s]
            ))

            # --- ML_1MTOPK (all emb_size=32, uncapped epochs with early_stop) ---
            jobs.append((
                f"main_ml1m_gformer_s{s}",
                ["--model_name", "GFormer", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 8192, "--b2", args.gf_b2_ml, "--reg_weight", 1e-4,
                 "--ssl_reg", args.gf_ssl_ml, "--ctra", 1e-3, "--keep_rate", args.gf_kr_ml,
                 "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", args.gf_spnn_ml,
                 "--epoch", 45, "--early_stop", 25, "--random_seed", s]
            ))
            jobs.append((
                f"main_ml1m_simgcl_s{s}",
                ["--model_name", "SimGCL", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--n_layers", 2, "--cl_rate", args.simgcl_cl_ml,
                 "--eps", 0.1, "--tau", 0.2, "--reg_weight", 0.0, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 8192, "--epoch", 80, "--early_stop", 15, "--random_seed", s]
            ))
            jobs.append((
                f"main_ml1m_lightgcn_s{s}",
                ["--model_name", "LightGCN", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                 "--batch_size", 8192, "--epoch", 120, "--early_stop", 15, "--random_seed", s]
            ))
            jobs.append((
                f"main_ml1m_bprmf_s{s}",
                ["--model_name", "BPRMF", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--lr", 1e-3, "--l2", 1e-6,
                 "--batch_size", 8192, "--epoch", 120, "--early_stop", 15, "--random_seed", s]
            ))
            jobs.append((
                f"main_ml1m_directau_s{s}",
                ["--model_name", "DirectAU", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--gamma", args.dau_g_ml, "--lr", 1e-3, "--l2", 1e-5,
                 "--batch_size", 2048, "--epoch", 60, "--early_stop", 15, "--random_seed", s]
            ))
            jobs.append((
                f"main_ml1m_buir_s{s}",
                ["--model_name", "BUIR", "--dataset", "ML_1MTOPK",
                 "--emb_size", 32, "--momentum", 0.995, "--lr", 1e-3, "--l2", 1e-6,
                 "--batch_size", 4096, "--epoch", 60, "--early_stop", 15, "--random_seed", s]
            ))

    elif ph == "allrank":
        # End-to-end full-catalog ranking training & evaluation (test_all=1) on Grocery & ML_1MTOPK
        for s in [0]:
            for ds, bs, ssl, kr, spnn, cl, dg, dl2, ep_base in [
                ("Grocery_and_Gourmet_Food", 4096, args.gf_ssl_groc, args.gf_kr_groc, args.gf_spnn_groc,
                 args.simgcl_cl_groc, args.dau_g_groc, 1e-6, 200),
                ("ML_1MTOPK", 8192, args.gf_ssl_ml, args.gf_kr_ml, args.gf_spnn_ml,
                 args.simgcl_cl_ml, args.dau_g_ml, 1e-5, 100),
            ]:
                tag = "groc" if "Grocery" in ds else "ml1m"
                jobs.append((
                    f"allrank_{tag}_gformer_s{s}",
                    ["--model_name", "GFormer", "--dataset", ds, "--test_all", 1, "--eval_batch_size", 512,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", bs,
                     "--b2", 1.0, "--reg_weight", 1e-4, "--ssl_reg", ssl, "--ctra", 1e-3, "--keep_rate", kr,
                     "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn,
                     "--epoch", 45, "--early_stop", 12, "--random_seed", s]
                ))
                jobs.append((
                    f"allrank_{tag}_simgcl_s{s}",
                    ["--model_name", "SimGCL", "--dataset", ds, "--test_all", 1, "--eval_batch_size", 512,
                     "--emb_size", 32, "--n_layers", 2, "--cl_rate", cl, "--eps", 0.1, "--tau", 0.2,
                     "--reg_weight", 0.0, "--lr", 1e-3, "--l2", 0, "--batch_size", bs,
                     "--epoch", 80, "--early_stop", 15, "--random_seed", s]
                ))
                jobs.append((
                    f"allrank_{tag}_lightgcn_s{s}",
                    ["--model_name", "LightGCN", "--dataset", ds, "--test_all", 1, "--eval_batch_size", 512,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", bs,
                     "--epoch", ep_base, "--early_stop", 20, "--random_seed", s]
                ))
                jobs.append((
                    f"allrank_{tag}_bprmf_s{s}",
                    ["--model_name", "BPRMF", "--dataset", ds, "--test_all", 1, "--eval_batch_size", 512,
                     "--emb_size", 32, "--lr", 1e-3, "--l2", 1e-6, "--batch_size", bs,
                     "--epoch", ep_base, "--early_stop", 20, "--random_seed", s]
                ))
                jobs.append((
                    f"allrank_{tag}_directau_s{s}",
                    ["--model_name", "DirectAU", "--dataset", ds, "--test_all", 1, "--eval_batch_size", 512,
                     "--emb_size", 32, "--gamma", dg, "--lr", 1e-3, "--l2", dl2, "--batch_size", 2048,
                     "--epoch", 80, "--early_stop", 15, "--random_seed", s]
                ))

    elif ph == "ablation":
        # Complete multi-seed ablation on BOTH Grocery (3 seeds 0..2) and ML_1MTOPK (2 seeds 0..1)
        for ds, tag, bs, ssl, kr, spnn, ep_lim, es_lim, seed_lst in [
            ("Grocery_and_Gourmet_Food", "groc", 4096, args.gf_ssl_groc, args.gf_kr_groc, args.gf_spnn_groc, 60, 15, [0, 1, 2]),
            ("ML_1MTOPK", "ml1m", 8192, args.gf_ssl_ml, args.gf_kr_ml, args.gf_spnn_ml, 45, 16, [0, 1]),
        ]:
            for s in seed_lst:
                common = ["--dataset", ds, "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                          "--batch_size", bs, "--reg_weight", 1e-4, "--keep_rate", kr,
                          "--epoch", ep_lim, "--early_stop", es_lim, "--random_seed", s]
                # 1. Legacy collapsed port (reg_mode=all, pnn_init=chorus, share_pnn=0)
                jobs.append((
                    f"abl_{tag}_legacy_collapsed_s{s}",
                    ["--model_name", "GFormer"] + common + [
                        "--b2", 1.0, "--ssl_reg", ssl, "--ctra", 1e-3,
                        "--reg_mode", "all", "--pnn_init", "chorus", "--share_pnn", 0]
                ))
                # 2. Fixed unshared vs shared PNN toggle (opposite of main spnn)
                alt_sp = 0 if spnn == 1 else 1
                jobs.append((
                    f"abl_{tag}_spnn{alt_sp}_s{s}",
                    ["--model_name", "GFormer"] + common + [
                        "--b2", 1.0, "--ssl_reg", ssl, "--ctra", 1e-3,
                        "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", alt_sp]
                ))
                # 3. -TE (GFormerNoPNN)
                jobs.append((
                    f"abl_{tag}_nopnn_s{s}",
                    ["--model_name", "GFormerNoPNN"] + common + [
                        "--b2", 1.0, "--ssl_reg", ssl, "--ctra", 1e-3,
                        "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", 0]
                ))
                # 4. RM (GFormerRandomMask)
                jobs.append((
                    f"abl_{tag}_randmask_s{s}",
                    ["--model_name", "GFormerRandomMask"] + common + [
                        "--b2", 1.0, "--ssl_reg", ssl, "--ctra", 1e-3,
                        "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn]
                ))
                # 5. -L_RD (b2=0)
                jobs.append((
                    f"abl_{tag}_b2zero_s{s}",
                    ["--model_name", "GFormer"] + common + [
                        "--b2", 0.0, "--ssl_reg", ssl, "--ctra", 1e-3,
                        "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn]
                ))
                # 6. w/o Uniform-CL & CIR (ssl_reg=0, ctra=0, keeps MAE + cross-view InfoNCE)
                jobs.append((
                    f"abl_{tag}_nouniformcl_s{s}",
                    ["--model_name", "GFormer"] + common + [
                        "--b2", 1.0, "--ssl_reg", 0.0, "--ctra", 0.0,
                        "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn]
                ))
                # 7. True w/o SSL (GFormerNoSSL: unmasked encoder + pairwise BPR only)
                jobs.append((
                    f"abl_{tag}_truenossl_s{s}",
                    ["--model_name", "GFormerNoSSL"] + common + [
                        "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", spnn]
                ))

    elif ph == "robust_noise":
        # Paper RQ3: Noise Perturbation (+10%, +20%, +30% spurious edges), 3 seeds (0..2)
        for s in [0, 1, 2]:
            for nlvl in ["Grocery_noise10", "Grocery_noise20", "Grocery_noise30"]:
                short = nlvl.replace("Grocery_", "")
                jobs.append((
                    f"rob_{short}_gformer_s{s}",
                    ["--model_name", "GFormer", "--dataset", nlvl,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
                     "--b2", 1.0, "--reg_weight", 1e-4, "--ssl_reg", args.gf_ssl_groc, "--ctra", 1e-3,
                     "--keep_rate", args.gf_kr_groc, "--reg_mode", "model", "--pnn_init", "official",
                     "--share_pnn", args.gf_spnn_groc, "--epoch", 70, "--early_stop", 18, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_randmask_s{s}",
                    ["--model_name", "GFormerRandomMask", "--dataset", nlvl,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
                     "--b2", 1.0, "--reg_weight", 1e-4, "--ssl_reg", args.gf_ssl_groc, "--ctra", 1e-3,
                     "--keep_rate", args.gf_kr_groc, "--reg_mode", "model", "--pnn_init", "official",
                     "--share_pnn", args.gf_spnn_groc, "--epoch", 70, "--early_stop", 18, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_simgcl_s{s}",
                    ["--model_name", "SimGCL", "--dataset", nlvl,
                     "--emb_size", 32, "--n_layers", 2, "--cl_rate", args.simgcl_cl_groc,
                     "--eps", 0.1, "--tau", 0.2, "--reg_weight", 0.0, "--lr", 1e-3, "--l2", 0,
                     "--batch_size", 4096, "--epoch", 90, "--early_stop", 18, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_lightgcn_s{s}",
                    ["--model_name", "LightGCN", "--dataset", nlvl,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                     "--batch_size", 4096, "--epoch", 200, "--early_stop", 20, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_bprmf_s{s}",
                    ["--model_name", "BPRMF", "--dataset", nlvl,
                     "--emb_size", 32, "--lr", 1e-3, "--l2", 1e-6,
                     "--batch_size", 4096, "--epoch", 200, "--early_stop", 20, "--random_seed", s]
                ))
        # Extra diagnostic checkpoint on Grocery_noise20: legacy collapsed GFormer (for RQ6 attention comparison)
        jobs.append((
            "rob_noise20_gformer_legacy_s0",
            ["--model_name", "GFormer", "--dataset", "Grocery_noise20",
             "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
             "--b2", 1.0, "--reg_weight", 1e-4, "--ssl_reg", args.gf_ssl_groc, "--ctra", 1e-3,
             "--keep_rate", args.gf_kr_groc, "--reg_mode", "all", "--pnn_init", "chorus",
             "--share_pnn", 0, "--epoch", 70, "--early_stop", 18, "--random_seed", 0]
        ))

    elif ph == "robust_sparse":
        # Paper RQ3: Stratified Sparsity (-20%, -50%, -80% edges, uncapped epochs!), 3 seeds (0..2)
        for s in [0, 1, 2]:
            for slvl in ["Grocery_sp20", "Grocery_sp50", "Grocery_sp80"]:
                short = slvl.replace("Grocery_", "")
                jobs.append((
                    f"rob_{short}_gformer_s{s}",
                    ["--model_name", "GFormer", "--dataset", slvl,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
                     "--b2", 1.0, "--reg_weight", 1e-4, "--ssl_reg", args.gf_ssl_groc, "--ctra", 1e-3,
                     "--keep_rate", args.gf_kr_groc, "--reg_mode", "model", "--pnn_init", "official",
                     "--share_pnn", args.gf_spnn_groc, "--epoch", 80, "--early_stop", 18, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_simgcl_s{s}",
                    ["--model_name", "SimGCL", "--dataset", slvl,
                     "--emb_size", 32, "--n_layers", 2, "--cl_rate", args.simgcl_cl_groc,
                     "--eps", 0.1, "--tau", 0.2, "--reg_weight", 0.0, "--lr", 1e-3, "--l2", 0,
                     "--batch_size", 4096, "--epoch", 100, "--early_stop", 20, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_lightgcn_s{s}",
                    ["--model_name", "LightGCN", "--dataset", slvl,
                     "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0,
                     "--batch_size", 4096, "--epoch", 250, "--early_stop", 25, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_bprmf_s{s}",
                    ["--model_name", "BPRMF", "--dataset", slvl,
                     "--emb_size", 32, "--lr", 1e-3, "--l2", 1e-6,
                     "--batch_size", 4096, "--epoch", 250, "--early_stop", 25, "--random_seed", s]
                ))
                jobs.append((
                    f"rob_{short}_directau_s{s}",
                    ["--model_name", "DirectAU", "--dataset", slvl,
                     "--emb_size", 32, "--gamma", args.dau_g_groc, "--lr", 1e-3, "--l2", 1e-6,
                     "--batch_size", 2048, "--epoch", 100, "--early_stop", 20, "--random_seed", s]
                ))

    elif ph == "lastfm":
        # 1-indexed LastFM paper consistency check (all-rank test_all=1, 3 seeds: 500, 0, 1)
        for s in [500, 0, 1]:
            jobs.append((
                f"lfm_gformer_b2_1e-6_s{s}",
                ["--model_name", "GFormer", "--dataset", "lastfm", "--test_all", 1, "--eval_batch_size", 512,
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
                 "--b2", 1e-6, "--reg_weight", 1e-4, "--ssl_reg", 1.0, "--ctra", 1e-3, "--keep_rate", 0.9,
                 "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", 0,
                 "--epoch", 100, "--early_stop", 25, "--random_seed", s]
            ))
            jobs.append((
                f"lfm_gformer_b2_1_s{s}",
                ["--model_name", "GFormer", "--dataset", "lastfm", "--test_all", 1, "--eval_batch_size", 512,
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
                 "--b2", 1.0, "--reg_weight", 1e-4, "--ssl_reg", 0.3, "--ctra", 1e-3, "--keep_rate", 0.9,
                 "--reg_mode", "model", "--pnn_init", "official", "--share_pnn", 1,
                 "--epoch", 100, "--early_stop", 25, "--random_seed", s]
            ))
            jobs.append((
                f"lfm_simgcl_s{s}",
                ["--model_name", "SimGCL", "--dataset", "lastfm", "--test_all", 1, "--eval_batch_size", 512,
                 "--emb_size", 32, "--n_layers", 2, "--cl_rate", 0.01, "--eps", 0.1, "--tau", 0.2,
                 "--reg_weight", 0.0, "--lr", 1e-3, "--l2", 0, "--batch_size", 4096,
                 "--epoch", 150, "--early_stop", 25, "--random_seed", s]
            ))
            jobs.append((
                f"lfm_lightgcn_s{s}",
                ["--model_name", "LightGCN", "--dataset", "lastfm", "--test_all", 1, "--eval_batch_size", 512,
                 "--emb_size", 32, "--n_layers", 2, "--lr", 1e-3, "--l2", 0, "--batch_size", 2048,
                 "--epoch", 300, "--early_stop", 30, "--random_seed", s]
            ))
    else:
        raise ValueError(f"Unknown phase: {ph}")

    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    help="Single phase or comma-separated list of phases: "
                         "calib,main5,allrank,ablation,robust_noise,robust_sparse,lastfm")
    ap.add_argument("--gf_ssl_groc", type=float, default=0.1)
    ap.add_argument("--gf_kr_groc", type=float, default=0.5)
    ap.add_argument("--gf_b2_groc", type=float, default=1.0)
    ap.add_argument("--gf_spnn_groc", type=int, default=1)
    ap.add_argument("--gf_ssl_ml", type=float, default=0.02)
    ap.add_argument("--gf_kr_ml", type=float, default=0.5)
    ap.add_argument("--gf_b2_ml", type=float, default=1.0)
    ap.add_argument("--gf_spnn_ml", type=int, default=1)
    ap.add_argument("--simgcl_cl_groc", type=float, default=0.01)
    ap.add_argument("--simgcl_cl_ml", type=float, default=0.01)
    ap.add_argument("--dau_g_groc", type=float, default=0.5)
    ap.add_argument("--dau_g_ml", type=float, default=0.3)
    args = ap.parse_args()

    phases = [p.strip() for p in args.phase.split(",") if p.strip()]
    for ph in phases:
        args.phase = ph
        jobs = build_jobs(args)
        print(f"=== Phase '{ph}' starting ({len(jobs)} jobs) ===", flush=True)
        t_all = time.time()
        for idx, (name, cli) in enumerate(jobs, 1):
            run_job(idx, len(jobs), ph, name, cli)
        print(f"=== Phase '{ph}' completed in {(time.time() - t_all)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
