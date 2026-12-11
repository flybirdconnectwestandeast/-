# -*- coding: UTF-8 -*-
"""GFormer: Graph Transformer for Recommendation (SIGIR'23) -- ReChorus edition.

Reference:
    Chaoliu Li, Lianghao Xia, Xubin Ren, Yaowen Ye, Yong Xu, Chao Huang.
    "Graph Transformer for Recommendation". SIGIR 2023.

Fixes & enhancements over the initial port:
1. Excludes ReChorus's reserved padding index 0 (user 0 / item 0) from graph self-loops,
   anchor-node shortest-path sampling, and full-catalog contrastive denominators.
2. Defaults --reg_mode to 'model' and --pnn_init to 'official' so sampler.pnn does not
   collapse to zero under Adam + L2 regularization.
3. Supports --share_pnn 1 to share the task-trained PNNLayer with the rationale sampler
   (aligning the implementation with Eq. (3) of the paper).
4. Caches full-graph propagation embeddings within each eval() pass (cleared on train(),
   eval(), and load_state_dict()), accelerating dev/test and test_all=1 by ~50x.
"""

import math

import numpy as np
import scipy.sparse as sp
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class GFormer(GeneralModel):
    reader = 'BaseReader'
    runner = 'GFormerRunner'
    extra_log_args = ['emb_size', 'n_layers', 'gt_weight', 'keep_rate', 'ssl_reg']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=32,
                            help='Size of embedding vectors.')
        parser.add_argument('--n_layers', type=int, default=2,
                            help='Number of GCN propagation layers.')
        parser.add_argument('--n_heads', type=int, default=4,
                            help='Number of heads in the graph transformer.')
        parser.add_argument('--gt_weight', type=float, default=0.1,
                            help='Weight of the graph-transformer branch (gtw).')
        parser.add_argument('--anchor_num', type=int, default=32,
                            help='Number of anchor nodes for the distance encoding.')
        parser.add_argument('--keep_rate', type=float, default=0.9,
                            help='Ratio of edges kept in the encoder view.')
        parser.add_argument('--sub_rate', type=float, default=0.1,
                            help='Ratio of edges kept in the rationale views.')
        parser.add_argument('--re_rate', type=float, default=0.8,
                            help='Ratio of edges re-sampled for the decoder view.')
        parser.add_argument('--add_rate', type=float, default=0.01,
                            help='Ratio of random edges added by the local graph sampler.')
        parser.add_argument('--ext_rate', type=float, default=0.5,
                            help='Ratio of extra noisy edges for the decoder view.')
        parser.add_argument('--ssl_reg', type=float, default=1.0,
                            help='Weight of the homogeneous uniformity contrastive loss.')
        parser.add_argument('--ctra', type=float, default=1e-3,
                            help='Weight of the rationale-complement independence loss.')
        parser.add_argument('--reg_weight', type=float, default=1e-4,
                            help='Weight of the L2 regularizer.')
        parser.add_argument('--b2', type=float, default=1.0,
                            help='Weight of the rationale-view BPR loss (lambda_1).')
        parser.add_argument('--refresh_steps', type=int, default=10,
                            help='Steps trained on the same augmented graph (fixSteps).')
        parser.add_argument('--reg_mode', type=str, default='model', choices=['all', 'model'],
                            help='L2 regularizer scope. "model" = predictive parameters only '
                                 '(official calcRegLoss(self.model), excludes sampler.pnn); '
                                 '"all" = legacy port behavior.')
        parser.add_argument('--pnn_init', type=str, default='official', choices=['chorus', 'official'],
                            help='PNN initialization. "official" = nn.Linear kaiming uniform; '
                                 '"chorus" = legacy BaseModel.init_weights N(0, 0.01).')
        parser.add_argument('--share_pnn', type=int, default=0, choices=[0, 1],
                            help='If 1, share the task-supervised pnn_layers[0] with LocalGraph '
                                 'so rationale discovery topology weights receive task gradients.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.n_heads = args.n_heads
        self.gt_weight = args.gt_weight
        self.anchor_num = args.anchor_num
        self.keep_rate = args.keep_rate
        self.sub_rate = args.sub_rate
        self.re_rate = args.re_rate
        self.add_rate = args.add_rate
        self.ext_rate = args.ext_rate
        self.ssl_reg = args.ssl_reg
        self.ctra = args.ctra
        self.reg_weight = args.reg_weight
        self.b2 = args.b2
        self.refresh_steps = args.refresh_steps
        self.reg_mode = getattr(args, 'reg_mode', 'model')
        self.pnn_init = getattr(args, 'pnn_init', 'official')
        self.share_pnn = getattr(args, 'share_pnn', 0)
        self.n_nodes = self.user_num + self.item_num

        # Detect whether ID 0 is an active entity or ReChorus's reserved padding slot
        has_zero_user = 0 in corpus.train_clicked_set and len(corpus.train_clicked_set[0]) > 0
        has_zero_item = any(0 in items for items in corpus.train_clicked_set.values())
        self.start_id = 0 if (has_zero_user or has_zero_item) else 1

        self.valid_user_ids = np.arange(self.start_id, self.user_num, dtype=np.int64)
        self.valid_item_nodes = np.arange(self.user_num + self.start_id, self.n_nodes, dtype=np.int64)
        self.valid_nodes = np.concatenate([self.valid_user_ids, self.valid_item_nodes])

        # ---- graph construction ----
        self._build_graph(corpus)
        self._define_params()
        self.apply(self.init_weights)
        if self.pnn_init == 'official':
            pnns = list(self.pnn_layers)
            if self.sampler.pnn is not None:
                pnns.append(self.sampler.pnn)
            for pnn in pnns:
                if hasattr(pnn, 'linear_hidden'):
                    nn.init.kaiming_uniform_(pnn.linear_hidden.weight, a=math.sqrt(5))
                    bound = 1.0 / math.sqrt(pnn.linear_hidden.in_features)
                    nn.init.uniform_(pnn.linear_hidden.bias, -bound, bound)

        self.step_in_view = 0
        self.encoder_adj = self.decoder_adj = self.sub_adj = self.cmp_adj = None
        self.anchorset_id = None
        self.dists_tensor = None
        self._eval_embeds = None
        self.pre_epoch()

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

    def _valid_self_loops(self, device):
        if self.start_id == 0:
            return torch.arange(self.n_nodes, device=device)
        u_loop = torch.arange(1, self.user_num, device=device)
        i_loop = torch.arange(self.user_num + 1, self.n_nodes, device=device)
        return torch.cat([u_loop, i_loop])

    # ------------------------------------------------------------------ #
    # graph / anchor preparation
    # ------------------------------------------------------------------ #
    def _build_graph(self, corpus):
        """Build the normalized user-item adjacency from the training clicks."""
        R = sp.dok_matrix((self.user_num, self.item_num), dtype=np.float32)
        for user, items in corpus.train_clicked_set.items():
            for item in items:
                R[user, item] = 1.0
        R = R.tocsr()

        mat = sp.vstack([
            sp.hstack([sp.csr_matrix((self.user_num, self.user_num)), R]),
            sp.hstack([R.transpose(), sp.csr_matrix((self.item_num, self.item_num))]),
        ]).tocsr()
        mat = (mat != 0) * 1.0

        diag = np.ones(self.n_nodes, dtype=np.float32)
        if self.start_id == 1:
            diag[0] = 0.0
            diag[self.user_num] = 0.0
        mat = ((mat + sp.diags(diag)) != 0) * 1.0

        self.norm_adj = self._sp2tensor(self._normalize_adj(mat))
        self.all_one_adj = self._sp2tensor(mat.tocoo())
        self.csgraph = mat.tocsr()

    @staticmethod
    def _normalize_adj(mat):
        degree = np.asarray(mat.sum(axis=-1)).flatten()
        with np.errstate(divide='ignore'):
            d_inv_sqrt = np.power(degree, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat = sp.diags(d_inv_sqrt)
        return d_mat.dot(mat).dot(d_mat).tocoo()

    def _sp2tensor(self, sp_mat):
        coo = sp_mat.tocoo().astype(np.float32)
        idxs = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        vals = torch.from_numpy(coo.data)
        return torch.sparse_coo_tensor(idxs, vals, torch.Size(coo.shape)).coalesce().to(self.device)

    def pre_epoch(self):
        """Resample anchor nodes (from valid active nodes only) and shortest-path distances."""
        anchors = np.random.choice(self.valid_nodes, size=self.anchor_num, replace=False)
        sp_dists = sp.csgraph.shortest_path(
            self.csgraph, directed=False, unweighted=True, indices=anchors
        )
        dists = np.where(np.isfinite(sp_dists), 1.0 / (sp_dists + 1.0), 0.0).astype(np.float32)
        self.anchorset_id = anchors
        self.dists_tensor = torch.from_numpy(dists).to(self.device)

    @torch.no_grad()
    def _refresh_views(self):
        """Re-sample the augmented graph views with the current embeddings."""
        ego = self._ego_embeds()
        att_edge, add_adj = self.sampler(self.all_one_adj, ego)
        self.encoder_adj, self.decoder_adj, self.sub_adj, self.cmp_adj = \
            self.masker(add_adj, att_edge)

    @torch.no_grad()
    def get_edge_attention(self):
        """Compute rationale attention weights over observed graph edges (for RQ6 diagnostics)."""
        ego = self._ego_embeds()
        pnn_mod = self.pnn_layers[0] if self.share_pnn else self.sampler.pnn
        topo_embeds = pnn_mod(ego, self.anchorset_id, self.dists_tensor)
        _, att = self.gt_layer(self.all_one_adj, topo_embeds)
        indices = self.all_one_adj._indices()
        return indices[0].cpu().numpy(), indices[1].cpu().numpy(), att.sum(dim=-1).cpu().numpy()

    # ------------------------------------------------------------------ #
    # model definition
    # ------------------------------------------------------------------ #
    def _define_params(self):
        self.u_embeddings = nn.Parameter(nn.init.xavier_uniform_(
            torch.empty(self.user_num, self.emb_size)))
        self.i_embeddings = nn.Parameter(nn.init.xavier_uniform_(
            torch.empty(self.item_num, self.emb_size)))
        self.gt_layer = GTLayer(self.emb_size, self.n_heads)
        self.gcn_layers = nn.ModuleList([GCNLayer() for _ in range(self.n_layers)])
        self.pnn_layers = nn.ModuleList([PNNLayer(self.emb_size, self.anchor_num)])
        self.sampler = LocalGraph(self.gt_layer, self, self.emb_size, self.anchor_num,
                                  share_pnn=bool(self.share_pnn))
        self.masker = RandomMaskSubgraphs(self.user_num, self.item_num, self)

    def _ego_embeds(self):
        return torch.cat([self.u_embeddings, self.i_embeddings], dim=0)

    # ------------------------------------------------------------------ #
    # propagation
    # ------------------------------------------------------------------ #
    def _propagate(self, adj):
        """Inference path: plain GCN stack over the full graph."""
        embeds = self._ego_embeds()
        embeds_lst = [embeds]
        for gcn in self.gcn_layers:
            embeds = gcn(adj, embeds_lst[-1])
            embeds_lst.append(embeds)
        return sum(embeds_lst)

    def _propagate_train(self):
        """Training path: main / rationale (sub) / complement (cmp) / decoder views."""
        embeds = self._ego_embeds()
        embeds_lst = [embeds]

        gt_cmp, _ = self.gt_layer(self.cmp_adj, embeds)
        c_list = [embeds, self.gt_weight * gt_cmp]
        gt_sub, _ = self.gt_layer(self.sub_adj, embeds)
        sub_list = [embeds, self.gt_weight * gt_sub]

        for gcn in self.gcn_layers:
            main = gcn(self.encoder_adj, embeds_lst[-1])
            rationale = gcn(self.sub_adj, embeds_lst[-1])
            complement = gcn(self.cmp_adj, embeds_lst[-1])
            embeds_lst.append(main)
            sub_list.append(rationale)
            c_list.append(complement)

        for pnn in self.pnn_layers:
            embeds_lst.append(pnn(embeds_lst[-1], self.anchorset_id, self.dists_tensor))

        gt_dec, _ = self.gt_layer(self.decoder_adj, embeds_lst[-1])
        embeds_lst.append(gt_dec)

        return sum(embeds_lst), sum(sub_list), sum(c_list)

    # ------------------------------------------------------------------ #
    # forward / loss
    # ------------------------------------------------------------------ #
    def forward(self, feed_dict):
        self.check_list = []
        users = feed_dict['user_id'].long()
        items = feed_dict['item_id'].long()
        is_train = feed_dict.get('phase', 'train') == 'train'

        if is_train:
            self._eval_embeds = None
            if self.step_in_view % self.refresh_steps == 0:
                self._refresh_views()
            self.step_in_view += 1
            embeds, sub_all, cmp_all = self._propagate_train()
        else:
            if self._eval_embeds is None:
                self._eval_embeds = self._propagate(self.norm_adj)
            embeds = self._eval_embeds
            sub_all = cmp_all = None

        u_all, i_all = embeds[:self.user_num], embeds[self.user_num:]
        u_vec, i_vec = u_all[users], i_all[items]
        prediction = (u_vec[:, None, :] * i_vec).sum(dim=-1)

        out_dict = {'prediction': prediction.reshape(feed_dict['batch_size'], -1)}
        if is_train:
            out_dict.update({
                'user_emb': u_all, 'item_emb': i_all,
                'subList': sub_all, 'cList': cmp_all,
                'users': users, 'items': items[:, 0], 'negs': items[:, 1:],
            })
        return out_dict

    def _contrast(self, nodes, all_embeds, all_embeds2=None):
        """log-sum-exp contrastive score excluding reserved padding slot 0."""
        s = self.start_id
        if all_embeds2 is not None:
            picked = all_embeds[nodes]
            return torch.logsumexp(picked @ all_embeds2[s:].t(), dim=-1).mean()
        uniq = torch.unique(nodes)
        picked = all_embeds[uniq]
        return torch.logsumexp(picked @ all_embeds[s:].t(), dim=-1).mean()

    @staticmethod
    def _contrast_nce(nodes, all_embeds, all_embeds2):
        picked, picked2 = all_embeds[nodes], all_embeds2[nodes]
        return torch.logsumexp(picked * picked2, dim=-1).mean()

    def _predictive_reg_loss(self):
        if self.reg_mode == 'model':
            reg_params = [self.u_embeddings, self.i_embeddings]
            reg_params += list(self.gt_layer.parameters())
            reg_params += list(self.pnn_layers.parameters())
            return self.reg_weight * sum(p.pow(2).sum() for p in reg_params)
        return self.reg_weight * sum(p.pow(2).sum() for p in self.parameters())

    def loss(self, out_dict):
        u_all, i_all = out_dict['user_emb'], out_dict['item_emb']
        sub_all, cmp_all = out_dict['subList'], out_dict['cList']
        users, items, negs = out_dict['users'], out_dict['items'], out_dict['negs']
        batch_size = users.shape[0]

        # main-view alignment term (paired with _contrast(users, u_all, i_all) -> InfoNCE L_Rec)
        anc_e, pos_e = u_all[users], i_all[items]
        bpr = -(anc_e * pos_e).sum(dim=-1).mean()

        # rationale-view BPR on the masked (sub) embeddings
        sub_u, sub_i = sub_all[:self.user_num], sub_all[self.user_num:]
        a2, p2 = sub_u[users], sub_i[items]
        n2 = i_all[negs]
        score = (a2 * p2).sum(dim=-1, keepdim=True) - (a2.unsqueeze(1) * n2).sum(dim=-1)
        bpr_rationale = -F.logsigmoid(score).sum() / batch_size

        reg = self._predictive_reg_loss()

        # multi-view contrastive learning
        contrast = (self._contrast(users, u_all) + self._contrast(items, i_all)) * self.ssl_reg \
            + self._contrast(users, u_all, i_all) \
            + self.ctra * self._contrast_nce(users, sub_all, cmp_all)

        return bpr + reg + contrast + self.b2 * bpr_rationale

    # ------------------------------------------------------------------ #
    # dataset
    # ------------------------------------------------------------------ #
    class Dataset(GeneralModel.Dataset):
        def actions_before_epoch(self):
            super().actions_before_epoch()      # negative sampling
            self.model.pre_epoch()              # resample anchors / distances
            self.model.step_in_view = 0         # restart the view-refresh counter


# ---------------------------------------------------------------------- #
# building blocks
# ---------------------------------------------------------------------- #
class GCNLayer(nn.Module):
    """Light-weight message passing: sparse matrix multiplication."""

    def forward(self, adj, embeds):
        return torch.sparse.mm(adj, embeds)


class PNNLayer(nn.Module):
    """Distance-aware propagation encoding (anchor-set shortest-path features)."""

    def __init__(self, emb_size, anchor_num):
        super().__init__()
        self.anchor_num = anchor_num
        self.linear_hidden = nn.Linear(2 * emb_size, emb_size)

    def forward(self, embeds, anchor_ids, dists):
        anchor_emb = embeds[anchor_ids].unsqueeze(0).expand(dists.shape[1], -1, -1)
        messages = anchor_emb * dists.t().unsqueeze(-1)
        self_feature = embeds.unsqueeze(1).expand(-1, self.anchor_num, -1)
        messages = torch.cat([messages, self_feature], dim=-1)
        return self.linear_hidden(messages).mean(dim=1)


class GTLayer(nn.Module):
    """Edge-level graph transformer: attention scores live on edges."""

    def __init__(self, emb_size, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = emb_size // n_heads
        self.qTrans = nn.Parameter(nn.init.xavier_uniform_(torch.empty(emb_size, emb_size)))
        self.kTrans = nn.Parameter(nn.init.xavier_uniform_(torch.empty(emb_size, emb_size)))
        self.vTrans = nn.Parameter(nn.init.xavier_uniform_(torch.empty(emb_size, emb_size)))

    def forward(self, adj, embeds):
        indices = adj._indices()
        rows, cols = indices[0, :], indices[1, :]
        row_embeds, col_embeds = embeds[rows], embeds[cols]

        q = (row_embeds @ self.qTrans).view(-1, self.n_heads, self.head_dim)
        k = (col_embeds @ self.kTrans).view(-1, self.n_heads, self.head_dim)
        v = (col_embeds @ self.vTrans).view(-1, self.n_heads, self.head_dim)

        att = torch.einsum('ehd, ehd -> eh', q, k).clamp(-10.0, 10.0)
        exp_att = torch.exp(att)
        denom = torch.zeros(adj.shape[0], self.n_heads, device=embeds.device)
        denom = denom.index_add_(0, rows, exp_att)[rows]
        att = exp_att / (denom + 1e-8)

        res = torch.einsum('eh, ehd -> ehd', att, v).reshape(-1, self.n_heads * self.head_dim)
        out = torch.zeros(adj.shape[0], self.n_heads * self.head_dim, device=embeds.device)
        out = out.index_add_(0, rows, res)
        return out, att


class LocalGraph(nn.Module):
    """Generative augmentation: add random edges, then score them with the GT."""

    def __init__(self, gt_layer, owner, emb_size, anchor_num, share_pnn=False):
        super().__init__()
        self.gt_layer = gt_layer
        object.__setattr__(self, 'owner', owner)
        self.pnn = None if share_pnn else PNNLayer(emb_size, anchor_num)

    def forward(self, adj, embeds):
        pnn_mod = self.owner.pnn_layers[0] if self.pnn is None else self.pnn
        embeds = pnn_mod(embeds, self.owner.anchorset_id, self.owner.dists_tensor)
        rows, cols = adj._indices()[0, :], adj._indices()[1, :]
        n_nodes = self.owner.n_nodes

        n_add = max(1, int(rows.shape[0] * self.owner.add_rate))
        add_rows = rows[torch.randint(0, rows.shape[0], (n_add,), device=embeds.device)]
        add_cols = cols[torch.randint(0, cols.shape[0], (n_add,), device=embeds.device)]

        loop = self.owner._valid_self_loops(embeds.device)
        new_rows = torch.cat([add_rows, add_cols, loop, rows])
        new_cols = torch.cat([add_cols, add_rows, loop, cols])

        # Deduplicate edges so values stay strictly binary (1.0)
        hashed = torch.unique(new_rows * n_nodes + new_cols)
        u_cols = hashed % n_nodes
        u_rows = (hashed - u_cols) // n_nodes

        add_adj = torch.sparse_coo_tensor(
            torch.stack([u_rows, u_cols]),
            torch.ones(hashed.shape[0], dtype=torch.float32, device=embeds.device),
            torch.Size([n_nodes, n_nodes]),
        ).coalesce()

        _, att = self.gt_layer(add_adj, embeds)
        return att.sum(dim=-1), add_adj


class RandomMaskSubgraphs(nn.Module):
    """Rationale-aware masking: split the graph into encoder / sub / cmp / decoder views."""

    def __init__(self, num_users, num_items, owner):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        object.__setattr__(self, 'owner', owner)
        self.n_nodes = num_users + num_items

    def _normalized_tensor(self, rows, cols):
        loop = self.owner._valid_self_loops(rows.device)
        rows = torch.cat([loop, rows])
        cols = torch.cat([loop, cols])
        hashed = torch.unique(rows * self.n_nodes + cols)
        u_cols = hashed % self.n_nodes
        u_rows = torch.div(hashed, self.n_nodes, rounding_mode='floor')

        deg = torch.zeros(self.n_nodes, dtype=torch.float32, device=rows.device)
        deg.scatter_add_(0, u_rows, torch.ones(u_rows.shape[0], dtype=torch.float32, device=rows.device))
        d_inv_sqrt = deg.pow(-0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        vals = d_inv_sqrt[u_rows] * d_inv_sqrt[u_cols]
        return torch.sparse_coo_tensor(
            torch.stack([u_rows, u_cols]), vals, torch.Size([self.n_nodes, self.n_nodes])
        ).coalesce()

    def _sample_edges(self, rows, att_edge, use_attention, rate):
        """Exact weighted sampling without replacement on GPU (Efraimidis-Spirakis 2006)."""
        k = int(rows.shape[0] * rate)
        att = att_edge.detach().to(torch.float64)
        if use_attention:
            weights = att + 0.001
        else:
            weights = torch.exp(-torch.clamp(att, max=3.0) - 1e-8)
        exp_rv = torch.empty_like(weights).exponential_()
        keys = exp_rv / weights.clamp_min(1e-12)
        _, keep = torch.topk(keys, k, largest=False, sorted=False)
        keep, _ = torch.sort(keep)
        return keep

    def _rationale_adj(self, rows, cols, att_edge, use_attention):
        keep = self._sample_edges(rows, att_edge, use_attention, self.owner.sub_rate)
        return self._normalized_tensor(rows[keep], cols[keep])

    def forward(self, adj, att_edge):
        rows, cols = adj._indices()[0, :], adj._indices()[1, :]
        keep = self._sample_edges(rows, att_edge, use_attention=False, rate=self.owner.keep_rate)

        keep_mask = torch.zeros(rows.shape[0], dtype=torch.bool, device=rows.device)
        keep_mask[keep] = True
        encoder_adj = self._normalized_tensor(rows[keep], cols[keep])

        # decoder view: dropped edges + re-sampled noise edges
        drop_rows, drop_cols = rows[~keep_mask], cols[~keep_mask]
        n_ext = int(drop_rows.shape[0] * self.owner.ext_rate)
        ext_rows = rows[torch.randint(0, rows.shape[0], (n_ext,), device=rows.device)]
        ext_cols = cols[torch.randint(0, cols.shape[0], (n_ext,), device=rows.device)]
        tmp_rows = torch.cat([ext_rows, drop_rows])
        tmp_cols = torch.cat([ext_cols, drop_cols])

        n_new = int(adj._values().shape[0] * self.owner.re_rate)
        new_rows = tmp_rows[torch.randint(0, tmp_rows.shape[0], (n_new,), device=rows.device)]
        new_cols = tmp_cols[torch.randint(0, tmp_cols.shape[0], (n_new,), device=rows.device)]

        loop = self.owner._valid_self_loops(rows.device)
        all_rows = torch.cat([new_rows, new_cols, loop, rows[keep]])
        all_cols = torch.cat([new_cols, new_rows, loop, cols[keep]])

        hashed = torch.unique(all_rows * self.n_nodes + all_cols)
        dec_cols = hashed % self.n_nodes
        dec_rows = (hashed - dec_cols) // self.n_nodes
        decoder_adj = torch.sparse_coo_tensor(
            torch.stack([dec_rows, dec_cols]),
            torch.ones(hashed.shape[0], device=rows.device, dtype=torch.float32),
            torch.Size([self.n_nodes, self.n_nodes]),
        ).coalesce()

        sub_adj = self._rationale_adj(rows, cols, att_edge, use_attention=True)
        cmp_adj = self._rationale_adj(rows, cols, att_edge, use_attention=False)
        return encoder_adj, decoder_adj, sub_adj, cmp_adj
