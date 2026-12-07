# -*- coding: utf-8 -*-
"""Numerical equivalence check: official HKUDS/GFormer inference vs the ReChorus port.

Loads the same weights into both implementations and compares the all-user /
all-item embeddings produced by the *test-time* path.
"""
import os, sys, pickle, argparse, types
import numpy as np
import torch
import scipy.sparse as sp

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# official HKUDS/GFormer checkout (not shipped with the repo; see README_GFormer.md)
OFF = os.environ.get("GFORMER_OFFICIAL_DIR", os.path.join(BASE, "_official_run", "GFormer-main"))
sys.path.insert(0, OFF)
sys.path.insert(0, os.path.join(BASE, "src"))

# ---- official Params (fake CLI) -------------------------------------------- #
import Params as P
P.args.user, P.args.item = 1889, 15376
P.args.latdim = 32
P.args.head = 4
P.args.gcn_layer = 2
P.args.pnn_layer = 1
P.args.anchor_set_num = 32
P.args.gtw = 0.1
import Model as OM

# ---- ReChorus port --------------------------------------------------------- #
os.chdir(os.path.join(BASE, "src"))
from models.general.GFormer import GFormer
from helpers.BaseReader import BaseReader
from main import parse_global_args
from helpers.GFormerRunner import GFormerRunner
from helpers.BaseRunner import BaseRunner

p = argparse.ArgumentParser()
p = parse_global_args(p); p = BaseReader.parse_data_args(p); p = BaseRunner.parse_runner_args(p)
p = GFormer.parse_model_args(p)
a = p.parse_args([])
a.dataset, a.path = 'lastfm', '../data/'
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
a.device = dev
corpus = pickle.load(open(os.path.join(BASE, "data", "lastfm", "BaseReader.pkl"), 'rb'))

ck = os.environ.get("GFORMER_CKPT", os.path.join(BASE, "model", "GFormer", "verify_b2_1e-6_seed500.pt"))
port = GFormer(a, corpus).to(dev)
port.load_state_dict(torch.load(ck, map_location=dev))
port.eval()

# ---- official model with the same weights ---------------------------------- #
gt = OM.GTLayer().to(dev)
off = OM.Model(gt).to(dev)
sd = torch.load(ck, map_location=dev)
mapping = {
    'uEmbeds': 'u_embeddings', 'iEmbeds': 'i_embeddings',
    'gtLayers.qTrans': 'gt_layer.qTrans', 'gtLayers.kTrans': 'gt_layer.kTrans',
    'gtLayers.vTrans': 'gt_layer.vTrans',
    'pnnLayers.0.linear_hidden.weight': 'pnn_layers.0.linear_hidden.weight',
    'pnnLayers.0.linear_hidden.bias': 'pnn_layers.0.linear_hidden.bias',
}
new_sd = {}
for k_off, k_port in mapping.items():
    new_sd[k_off] = sd[k_port]
missing, unexpected = off.load_state_dict(new_sd, strict=False)
print('missing keys in official model:', [k for k in missing if 'linear_out' in k or 'position' in k] or missing)
print('unexpected keys:', unexpected)

# handler stub
handler = types.SimpleNamespace()
handler.torchBiAdj = port.norm_adj
handler.allOneAdj = port.all_one_adj
handler.anchorset_id = port.anchorset_id
handler.dists_array = port.dists_tensor.detach().cpu().numpy()

off.eval()
with torch.no_grad():
    full = handler.torchBiAdj
    u_off, i_off, _, _ = off(handler, True, full, full, full)
    emb = port._propagate(port.norm_adj)
    u_port, i_port = emb[:port.user_num], emb[port.user_num:]

du = (u_off - u_port).abs().max().item()
di = (i_off - i_port).abs().max().item()
print('max |delta user emb| = %.3e   max |delta item emb| = %.3e' % (du, di))
print('user emb scale = %.3f, item emb scale = %.3f' % (u_port.abs().max().item(), i_port.abs().max().item()))
