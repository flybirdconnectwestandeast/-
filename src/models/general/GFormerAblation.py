# -*- coding: UTF-8 -*-
"""Ablation variants of the ReChorus GFormer port, mirroring and extending Paper RQ2.

GFormerNoPNN      -- Paper "-TE": replaces topology-embedding (PNN) with identity.
GFormerRandomMask -- Paper "RM": ignores rationale attention and masks edges uniformly.
GFormerNoSSL      -- True "w/o SSL": disables masked graph autoencoding views and all
                     self-supervised contrastive losses, training the unmasked GFormer
                     encoder (GCN + PNN + GT) with standard pairwise BPR + L2 reg.
                     (Separates genuine SSL removal from merely zeroing ssl_reg/ctra.)
"""

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.general.GFormer import GFormer as _GFormer


class IdentityPNN(nn.Module):
    def forward(self, embeds, anchor_ids=None, dists=None):
        return embeds


class GFormerNoPNN(_GFormer):
    @staticmethod
    def parse_model_args(parser):
        return _GFormer.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.pnn_layers = nn.ModuleList([IdentityPNN()])
        if self.sampler.pnn is not None:
            self.sampler.pnn = IdentityPNN()


def _uniform_sample(self_, rows, att_edge, use_attention, rate):
    n = rows.shape[0]
    k = int(n * rate)
    keep = torch.randperm(n, device=rows.device)[:k]
    keep, _ = torch.sort(keep)
    return keep


class GFormerRandomMask(_GFormer):
    @staticmethod
    def parse_model_args(parser):
        return _GFormer.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.masker._sample_edges = types.MethodType(_uniform_sample, self.masker)


class GFormerNoSSL(_GFormer):
    """True w/o-SSL ablation: unmasked propagation + pairwise BPR loss (no MAE views, no CL)."""

    @staticmethod
    def parse_model_args(parser):
        return _GFormer.parse_model_args(parser)

    def _propagate_unmasked_train(self):
        embeds = self._ego_embeds()
        embeds_lst = [embeds]
        for gcn in self.gcn_layers:
            embeds_lst.append(gcn(self.norm_adj, embeds_lst[-1]))
        for pnn in self.pnn_layers:
            embeds_lst.append(pnn(embeds_lst[-1], self.anchorset_id, self.dists_tensor))
        gt_full, _ = self.gt_layer(self.all_one_adj, embeds_lst[-1])
        embeds_lst.append(self.gt_weight * gt_full)
        return sum(embeds_lst)

    def forward(self, feed_dict):
        self.check_list = []
        users = feed_dict['user_id'].long()
        items = feed_dict['item_id'].long()
        is_train = feed_dict.get('phase', 'train') == 'train'

        if is_train:
            self._eval_embeds = None
            embeds = self._propagate_unmasked_train()
        else:
            if self._eval_embeds is None:
                self._eval_embeds = self._propagate(self.norm_adj)
            embeds = self._eval_embeds

        u_all, i_all = embeds[:self.user_num], embeds[self.user_num:]
        u_vec, i_vec = u_all[users], i_all[items]
        prediction = (u_vec[:, None, :] * i_vec).sum(dim=-1)

        out_dict = {'prediction': prediction.reshape(feed_dict['batch_size'], -1)}
        if is_train:
            out_dict.update({
                'user_emb': u_all, 'item_emb': i_all,
                'users': users, 'items': items[:, 0], 'negs': items[:, 1:],
            })
        return out_dict

    def loss(self, out_dict):
        u_all, i_all = out_dict['user_emb'], out_dict['item_emb']
        users, items, negs = out_dict['users'], out_dict['items'], out_dict['negs']
        u_e = u_all[users]
        pos_e = i_all[items]
        neg_e = i_all[negs]
        score = (u_e * pos_e).sum(dim=-1, keepdim=True) - (u_e.unsqueeze(1) * neg_e).sum(dim=-1)
        bpr = -F.logsigmoid(score).mean()
        reg = self._predictive_reg_loss()
        return bpr + reg
