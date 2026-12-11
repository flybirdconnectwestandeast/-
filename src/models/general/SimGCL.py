# -*- coding: UTF-8 -*-
"""SimGCL: Simple Graph Contrastive Learning for Recommendation (SIGIR'22) -- ReChorus edition.

Reference:
    Junliang Yu, Hongzhi Yin, Xin Xia, Tong Chen, Lizhen Cui, Quoc Viet Hung Nguyen.
    "Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation".
    SIGIR 2022.

Provides a representative SOTA GNN + SSL baseline sharing the exact same 2-layer LightGCN
backbone capacity (emb_size=32, n_layers=2) as LightGCN and GFormer.
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class SimGCL(GeneralModel):
    reader = 'BaseReader'
    runner = 'GFormerRunner'
    extra_log_args = ['emb_size', 'n_layers', 'cl_rate', 'eps', 'tau']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=32,
                            help='Size of embedding vectors.')
        parser.add_argument('--n_layers', type=int, default=2,
                            help='Number of LightGCN propagation layers.')
        parser.add_argument('--cl_rate', type=float, default=0.2,
                            help='Weight lambda of the SimGCL contrastive loss.')
        parser.add_argument('--eps', type=float, default=0.1,
                            help='Magnitude epsilon of uniform embedding noise.')
        parser.add_argument('--tau', type=float, default=0.2,
                            help='Temperature tau in InfoNCE contrastive loss.')
        parser.add_argument('--reg_weight', type=float, default=1e-4,
                            help='L2 regularization weight on batch ego embeddings.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.cl_rate = args.cl_rate
        self.eps = args.eps
        self.tau = args.tau
        self.reg_weight = args.reg_weight

        self.norm_adj = self._build_adjmat(corpus.n_users, corpus.n_items, corpus.train_clicked_set)
        self._define_params()
        self._eval_embeds = None

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_embeds = None
        return self

    def eval(self):
        super().eval()
        self._eval_embeds = None
        return self

    def load_state_dict(self, state_dict, strict: bool = True):
        self._eval_embeds = None
        return super().load_state_dict(state_dict, strict=strict)

    def _build_adjmat(self, user_count, item_count, train_mat):
        R = sp.dok_matrix((user_count, item_count), dtype=np.float32)
        for user, items in train_mat.items():
            for item in items:
                R[user, item] = 1.0
        R = R.tocsr()

        adj_mat = sp.vstack([
            sp.hstack([sp.csr_matrix((user_count, user_count)), R]),
            sp.hstack([R.transpose(), sp.csr_matrix((item_count, item_count))]),
        ]).tocsr()

        rowsum = np.asarray(adj_mat.sum(1)).flatten()
        with np.errstate(divide='ignore'):
            d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat = sp.diags(d_inv_sqrt)
        coo = d_mat.dot(adj_mat).dot(d_mat).tocoo().astype(np.float32)

        idxs = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        vals = torch.from_numpy(coo.data)
        return torch.sparse_coo_tensor(idxs, vals, torch.Size(coo.shape)).coalesce().to(self.device)

    def _define_params(self):
        self.u_embeddings = nn.Parameter(nn.init.xavier_uniform_(
            torch.empty(self.user_num, self.emb_size)))
        self.i_embeddings = nn.Parameter(nn.init.xavier_uniform_(
            torch.empty(self.item_num, self.emb_size)))

    def _propagate(self, perturbed: bool = False):
        ego = torch.cat([self.u_embeddings, self.i_embeddings], dim=0)
        all_embs = [] if perturbed else [ego]
        for _ in range(self.n_layers):
            ego = torch.sparse.mm(self.norm_adj, ego)
            if perturbed:
                noise = torch.rand_like(ego)
                ego = ego + torch.sign(ego) * F.normalize(noise, dim=-1) * self.eps
            all_embs.append(ego)
        out = torch.stack(all_embs, dim=1).mean(dim=1)
        return out[:self.user_num], out[self.user_num:]

    @staticmethod
    def _info_nce(view1, view2, tau: float):
        v1 = F.normalize(view1, dim=-1)
        v2 = F.normalize(view2, dim=-1)
        logits = (v1 @ v2.t()) / tau
        return -F.log_softmax(logits, dim=-1).diag().mean()

    def forward(self, feed_dict):
        self.check_list = []
        users = feed_dict['user_id'].long()
        items = feed_dict['item_id'].long()
        is_train = feed_dict.get('phase', 'train') == 'train'

        if is_train:
            self._eval_embeds = None
            u_all, i_all = self._propagate(perturbed=False)
        else:
            if self._eval_embeds is None:
                self._eval_embeds = self._propagate(perturbed=False)
            u_all, i_all = self._eval_embeds

        u_vec = u_all[users]
        i_vec = i_all[items]
        prediction = (u_vec[:, None, :] * i_vec).sum(dim=-1)

        out_dict = {'prediction': prediction.reshape(feed_dict['batch_size'], -1)}
        if is_train:
            out_dict.update({
                'users': users,
                'pos_items': items[:, 0],
                'neg_items': items[:, 1:],
            })
        return out_dict

    def loss(self, out_dict):
        bpr_loss = super().loss(out_dict)
        users = out_dict['users']
        pos_items = out_dict['pos_items']
        neg_items = out_dict['neg_items']

        u_idx = torch.unique(users)
        i_idx = torch.unique(pos_items)

        u_v1, i_v1 = self._propagate(perturbed=True)
        u_v2, i_v2 = self._propagate(perturbed=True)

        cl_loss = self._info_nce(u_v1[u_idx], u_v2[u_idx], self.tau) + \
                  self._info_nce(i_v1[i_idx], i_v2[i_idx], self.tau)

        reg_loss = self.reg_weight * (
            self.u_embeddings[users].norm(2).pow(2)
            + self.i_embeddings[pos_items].norm(2).pow(2)
            + self.i_embeddings[neg_items].norm(2).pow(2)
        ) / (2.0 * users.shape[0])

        return bpr_loss + self.cl_rate * cl_loss + reg_loss
