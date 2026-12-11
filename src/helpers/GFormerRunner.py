# -*- coding: UTF-8 -*-
"""Custom runner for GFormer (and SimGCL / unshuffled GeneralModel variants).

1. Clips gradient L2 norm to 20 before optimizer.step(), matching HKUDS/GFormer.
2. Preserves column 0 as the positive item (no candidate column shuffling).
3. Uses vectorized GPU batch slicing for GeneralModel.Dataset to eliminate Python
   per-sample DataLoader overhead while preserving exact batch semantics.
"""

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from utils import utils
from models.BaseModel import GeneralModel
from helpers.BaseRunner import BaseRunner


def build_fast_train_tensors(dataset):
    if type(dataset)._get_feed_dict is not GeneralModel.Dataset._get_feed_dict:
        return None
    u_arr = np.asarray(dataset.data['user_id'], dtype=np.int64)
    pos_arr = np.asarray(dataset.data['item_id'], dtype=np.int64)[:, None]
    negs = dataset.data.get('neg_items', None)
    if negs is not None and len(negs) > 0 and len(negs[0]) > 0:
        neg_arr = np.asarray(negs, dtype=np.int64)
        i_arr = np.hstack([pos_arr, neg_arr])
    else:
        i_arr = pos_arr
    dev = dataset.model.device
    return torch.from_numpy(u_arr).to(dev), torch.from_numpy(i_arr).to(dev)


class GFormerRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        return BaseRunner.parse_runner_args(parser)

    def fit(self, dataset, epoch=-1) -> float:
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        dataset.actions_before_epoch()

        model.train()
        loss_lst = list()
        fast_tensors = build_fast_train_tensors(dataset)
        if fast_tensors is not None:
            u_all, i_all = fast_tensors
            n_total = u_all.shape[0]
            perm = torch.randperm(n_total, device=model.device)
            for start in range(0, n_total, self.batch_size):
                idx = perm[start:start + self.batch_size]
                batch = {
                    'user_id': u_all[idx],
                    'item_id': i_all[idx],
                    'batch_size': int(idx.shape[0]),
                    'phase': 'train',
                }
                model.optimizer.zero_grad()
                out_dict = model(batch)
                loss = model.loss(out_dict)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=20, norm_type=2)
                model.optimizer.step()
                loss_lst.append(float(loss.detach().item()))
            return float(np.mean(loss_lst))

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
