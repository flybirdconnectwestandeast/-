# -*- coding: UTF-8 -*-
"""DIAGNOSTIC VARIANT of GFormer -- not part of the ported model.

Identical to models.general.GFormer.GFormer except that the L2 regularizer is
restricted to the parameters of the *predictive* model, exactly as in the
official implementation (Utils.Utils.calcRegLoss(self.model)), where the
generative-augmentation modules (LocalGraph / RandomMaskSubgraphs) live in the
training loop (Coach) and are therefore *not* regularized.

In the original port, sum(p.pow(2).sum() for p in self.parameters()) also
covers sampler.pnn.  Because that module never receives a task gradient
(augmentation runs under torch.no_grad), Adam's normalized step drives it to
exactly zero, so the rationale sampler degenerates to a fixed random mask.
"""

import torch
import torch.nn.functional as F

from models.general.GFormer import GFormer as _GFormer


class GFormerRegFix(_GFormer):
    @staticmethod
    def parse_model_args(parser):
        return _GFormer.parse_model_args(parser)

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

        anc_e, pos_e = u_all[users], i_all[items]
        bpr = -(anc_e * pos_e).sum(dim=-1).mean()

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
