# -*- coding: utf-8 -*-
"""Numerical equivalence check: official HKUDS/GFormer inference vs the ReChorus port.

Loads the same weights into both implementations (accounting for ReChorus's 1-indexed
padding slot 0) and compares the all-user / all-item embeddings produced at test time.
"""
import argparse
import os
import pickle
import sys
import types
import numpy as np
import scipy.sparse as sp
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFF = os.environ.get("GFORMER_OFFICIAL_DIR", os.path.join(BASE, "_official_run", "GFormer-main"))
sys.path.insert(0, OFF)
sys.path.insert(0, os.path.join(BASE, "src"))

import Params as P
P.args.user, P.args.item = 1889, 15376
P.args.latdim = 32
P.args.head = 4
P.args.gcn_layer = 2
P.args.pnn_layer = 1
P.args.anchor_set_num = 32
P.args.gtw = 0.1
import Model as OM

os.chdir(os.path.join(BASE, "src"))
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from main import parse_global_args
from models.general.GFormer import GFormer

p = argparse.ArgumentParser()
p = parse_global_args(p)
p = BaseReader.parse_data_args(p)
p = BaseRunner.parse_runner_args(p)
p = GFormer.parse_model_args(p)
a = p.parse_args([])
a.dataset, a.path = 'lastfm', '../data/'
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
a.device = dev

pkl_path = os.path.join(BASE, "data", "lastfm", "BaseReader.pkl")
if os.path.exists(pkl_path):
    corpus = pickle.load(open(pkl_path, 'rb'))
else:
    corpus = BaseReader(argparse.Namespace(path='../data/', dataset='lastfm', sep='\t'))
    pickle.dump(corpus, open(pkl_path, 'wb'))

port = GFormer(a, corpus).to(dev)
ck = os.environ.get("GFORMER_CKPT", "")
if ck and os.path.exists(ck):
    sd = torch.load(ck, map_location=dev)
    if sd['u_embeddings'].shape[0] == port.user_num:
        port.load_state_dict(sd)
port.eval()
sd = port.state_dict()
s = port.start_id

gt = OM.GTLayer().to(dev)
off = OM.Model(gt).to(dev)
new_sd = {
    'uEmbeds': sd['u_embeddings'][s:],
    'iEmbeds': sd['i_embeddings'][s:],
    'gtLayers.qTrans': sd['gt_layer.qTrans'],
    'gtLayers.kTrans': sd['gt_layer.kTrans'],
    'gtLayers.vTrans': sd['gt_layer.vTrans'],
    'pnnLayers.0.linear_hidden.weight': sd['pnn_layers.0.linear_hidden.weight'],
    'pnnLayers.0.linear_hidden.bias': sd['pnn_layers.0.linear_hidden.bias'],
}
missing, unexpected = off.load_state_dict(new_sd, strict=False)
print('missing keys in official model:', [k for k in missing if 'linear_out' in k or 'position' in k] or missing)
print('unexpected keys:', unexpected)

# Build corresponding 0-indexed official normalized adjacency from the same interactions
R = sp.dok_matrix((P.args.user, P.args.item), dtype='float32')
for u, items in corpus.train_clicked_set.items():
    if u >= s:
        for it in items:
            if it >= s:
                R[u - s, it - s] = 1.0
R = R.tocsr()
mat = sp.vstack([
    sp.hstack([sp.csr_matrix((P.args.user, P.args.user)), R]),
    sp.hstack([R.transpose(), sp.csr_matrix((P.args.item, P.args.item))]),
]).tocsr()
mat = ((mat != 0) * 1.0 + sp.eye(mat.shape[0])) * 1.0
# Independently normalize using official DataHandler.normalizeAdj formula: mat.dot(D^-1/2).T.dot(D^-1/2)
deg_off = np.asarray(mat.sum(axis=-1)).flatten()
with np.errstate(divide='ignore'):
    d_inv_off = np.power(deg_off, -0.5)
d_inv_off[np.isinf(d_inv_off)] = 0.0
d_mat_off = sp.diags(d_inv_off)
off_mat = mat.dot(d_mat_off).transpose().dot(d_mat_off).tocoo()
off_adj = port._sp2tensor(off_mat)

handler = types.SimpleNamespace()
handler.torchBiAdj = off_adj

off.eval()
with torch.no_grad():
    u_off, i_off, _, _ = off(handler, True, off_adj, off_adj, off_adj)
    emb = port._propagate(port.norm_adj)
    u_port, i_port = emb[s:port.user_num], emb[port.user_num + s:]

du = (u_off - u_port).abs().max().item()
di = (i_off - i_port).abs().max().item()
print('max |delta user emb| = %.3e   max |delta item emb| = %.3e' % (du, di))
print('user emb scale = %.3f, item emb scale = %.3f' % (u_port.abs().max().item(), i_port.abs().max().item()))
