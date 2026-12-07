# -*- coding: UTF-8 -*-
"""Ablation variants of the ReChorus GFormer port, mirroring the paper's RQ2.

GFormerNoPNN      -- the paper's "-TE": the topology-embedding module (PNN, i.e.
                     global topology injection) is replaced by the identity.
GFormerRandomMask -- the paper's "RM": the rationale-aware mask sampler ignores
                     the graph-transformer attention and masks uniformly.
"""

import types

import numpy as np
import torch.nn as nn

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
        object.__setattr__(self.sampler, 'pnn', IdentityPNN())


def _uniform_sample(self_, rows, att_edge, use_attention, rate):
    n = rows.shape[0]
    keep = np.random.choice(np.arange(n), int(n * rate), replace=False)
    keep.sort()
    return keep


class GFormerRandomMask(_GFormer):
    @staticmethod
    def parse_model_args(parser):
        return _GFormer.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.masker._sample_edges = types.MethodType(_uniform_sample, self.masker)
