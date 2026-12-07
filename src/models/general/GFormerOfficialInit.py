# -*- coding: UTF-8 -*-
"""DIAGNOSTIC VARIANT of GFormer -- official initialisation + official reg scope.

Two deviations of the ReChorus port relative to HKUDS/GFormer are undone here:

1. BaseModel.init_weights (normal std 0.01) is applied to the PNN linear layers;
   the official code keeps nn.Linear's default init (kaiming uniform, std ~0.18
   for a 32x32 projection).  Restored below.
2. The L2 regulariser covers sampler.pnn (see GFormerRegFix); restricted here to
   the predictive model, as Utils.calcRegLoss(self.model) does.

Everything else is inherited from the port.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.general.GFormer import GFormer as _GFormer


class GFormerOfficialInit(_GFormer):
    @staticmethod
    def parse_model_args(parser):
        return _GFormer.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        pnns = list(self.pnn_layers) + [self.sampler.pnn]
        for pnn in pnns:
            lin = pnn.linear_hidden
            nn.init.kaiming_uniform_(lin.weight, a=math.sqrt(5))
            bound = 1.0 / math.sqrt(lin.in_features)
            nn.init.uniform_(lin.bias, -bound, bound)

    def _reg_params(self):
        params = [self.u_embeddings, self.i_embeddings]
        params += list(self.gt_layer.parameters())
        params += list(self.pnn_layers.parameters())
        return params

    def loss(self, out_dict):
        u_all, i_all = out_dict['user_emb'], out_dict['item_emb']
        sub_all, cmp_all = out_dict['subList'], out_dict['cList']
        users, items, negs = out_dict['users'], out_dict['items'], out_dict['negs']
        batch_size = users.shape[0]

        bpr = -(u_all[users] * i_all[items]).sum(dim=-1).mean()

        sub_u, sub_i = sub_all[:self.user_num], sub_all[self.user_num:]
        a2, p2 = sub_u[users], sub_i[items]
        n2 = i_all[negs]
        score = (a2 * p2).sum(dim=-1, keepdim=True) - (a2.unsqueeze(1) * n2).sum(dim=-1)
        bpr_rationale = -F.logsigmoid(score).sum() / batch_size

        reg = self.reg_weight * sum(p.pow(2).sum() for p in self._reg_params())

        contrast = (self._contrast(users, u_all) + self._contrast(items, i_all)) * self.ssl_reg \
            + self._contrast(users, u_all, i_all) \
            + self.ctra * self._contrast_nce(users, sub_all, cmp_all)

        return bpr + reg + contrast + self.b2 * bpr_rationale
