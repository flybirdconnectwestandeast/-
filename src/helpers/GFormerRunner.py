# -*- coding: UTF-8 -*-
"""Custom runner for GFormer.

GFormer combines a BPR objective with multi-view contrastive losses, which
produce gradients of very different magnitudes. The original implementation
clips the gradient norm to 20 before every optimizer step. ReChorus's
BaseRunner does not clip, so this runner only overrides ``fit`` to add the
clipping; every other behaviour is inherited unchanged.

Note: unlike ``BaseRunner.fit``, candidates are *not* shuffled. GFormer's loss
reads the positive item from column 0 of ``item_id`` directly, and its score for
a column depends only on the (user, item) pair, so the positional safeguard is
not needed and keeping the order preserves the candidate/negative alignment.
"""

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from utils import utils
from helpers.BaseRunner import BaseRunner


class GFormerRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        return BaseRunner.parse_runner_args(parser)

    def fit(self, dataset, epoch=-1) -> float:
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        dataset.actions_before_epoch()  # must sample before multi thread start

        model.train()
        loss_lst = list()
        dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
                        collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
        for batch in tqdm(dl, leave=False, desc='Epoch {:<3}'.format(epoch), ncols=100, mininterval=1):
            batch = utils.batch_to_gpu(batch, model.device)

            model.optimizer.zero_grad()
            out_dict = model(batch)
            loss = model.loss(out_dict)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=20, norm_type=2)
            model.optimizer.step()
            loss_lst.append(loss.detach().cpu().data.numpy())
        return np.mean(loss_lst).item()
