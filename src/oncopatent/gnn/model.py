"""GraphSAGE link predictor (PyTorch Geometric) and its no-message-passing MLP twin.

Encoder: Linear(features -> hidden), then `num_layers` residual SAGEConv layers (mean aggregation,
which is pure PyTorch, so no torch_scatter / torch_sparse needed) over the undirected training graph.
The MLP twin swaps each SAGEConv for a Linear layer, so it has the same depth and decoder and differs
only in message passing. That isolates what the graph adds over the node features.
Decoder (asymmetric, citing u -> cited v): MLP([h_u * h_v, h_u, h_v, dt, cos]), dt = priority gap in decades,
cos = cosine of the raw input embeddings (so the learned models start from what the 6a baseline knows).

Training mimics the test setting: each epoch a random 15% of citing nodes are *isolated* (all their
edges removed from message passing and their degree features zeroed, like a brand-new filing) and
their out-edges plus 20% of the remaining edges become supervision targets. Negatives: one random and
one same-CPC per positive, drawn among nodes known at T with no training-time link.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from torch import nn

from oncopatent.gnn.graph import NegativeSampler, TemporalGraph

log = logging.getLogger(__name__)


N_NUMERIC = 3


def node_features(emb: np.ndarray, n: int, mp_edges: np.ndarray, mp_recent: np.ndarray) -> torch.Tensor:
    """[embedding | log1p(in-degree) | log1p(recent in-degree) | log1p(out-degree)], all degrees counted on
    the message-passing edges (recent = cited in the `recent_years` before the cutoff)."""
    u, v = mp_edges
    indeg = np.bincount(v, minlength=n).astype(np.float32)
    recent = np.bincount(v[mp_recent], minlength=n).astype(np.float32)
    outdeg = np.bincount(u, minlength=n).astype(np.float32)
    x = np.hstack([emb.astype(np.float32), np.log1p(indeg)[:, None], np.log1p(recent)[:, None],
                   np.log1p(outdeg)[:, None]])
    return torch.from_numpy(x)


def undirected_index(edges: np.ndarray) -> torch.Tensor:
    u, v = edges
    return torch.from_numpy(np.vstack([np.concatenate([u, v]), np.concatenate([v, u])]).astype(np.int64))


class LinkModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.2,
                 use_graph: bool = True):
        super().__init__()
        from torch_geometric.nn import SAGEConv

        self.use_graph = use_graph
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList(
            [SAGEConv(hidden, hidden) if use_graph else nn.Linear(hidden, hidden) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.dec = nn.Sequential(nn.Linear(3 * hidden + 2, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))
        self.pair_emb: torch.Tensor | None = None  # raw L2-normalised embeddings for the cosine pair feature

    def set_pair_embeddings(self, emb: np.ndarray) -> LinkModel:
        self.pair_emb = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32))
        return self

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.inp(x))
        for layer in self.layers:
            z = layer(h, edge_index) if self.use_graph else layer(h)
            h = h + self.drop(torch.relu(z))
        return h

    def decode(self, h: torch.Tensor, u: torch.Tensor, v: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Pair score. `u` may index an appended block of isolated copies (row n + i = node i), so the
        cosine feature looks embeddings up modulo n."""
        hu, hv = h[u], h[v]
        if self.pair_emb is not None:
            n = self.pair_emb.shape[0]
            cos = (self.pair_emb[u % n] * self.pair_emb[v % n]).sum(dim=1)
        else:
            cos = torch.zeros_like(dt)
        return self.dec(torch.cat([hu * hv, hu, hv, dt[:, None], cos[:, None]], dim=1)).squeeze(-1)


def _dt(g: TemporalGraph, u: np.ndarray, v: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((g.prio_year[u] - g.prio_year[v]) / 10.0).astype(np.float32))


def train_link_model(g: TemporalGraph, emb: np.ndarray, *, use_graph: bool, hidden: int, num_layers: int,
                     epochs: int, lr: float, seed: int, isolate_frac: float = 0.15, sup_frac: float = 0.2,
                     dropout: float = 0.2, weight_decay: float = 1e-5) -> tuple[LinkModel, dict]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n, (eu, ev) = g.n, g.train
    train_keys = np.unique(np.concatenate([eu * n + ev, ev * n + eu]))  # only what is known at T
    sampler = NegativeSampler(g, g.known, train_keys)
    model = LinkModel(emb.shape[1] + N_NUMERIC, hidden, num_layers, dropout, use_graph).set_pair_embeddings(emb)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    citing = np.unique(eu)
    t0, losses = time.time(), []
    for _ in range(epochs):
        model.train()
        iso = rng.choice(citing, size=max(1, int(isolate_frac * len(citing))), replace=False)
        iso_mask = np.zeros(n, bool)
        iso_mask[iso] = True
        touches_iso = iso_mask[eu] | iso_mask[ev]
        sup = (iso_mask[eu]) | (~touches_iso & (rng.random(len(eu)) < sup_frac))
        mp = ~touches_iso & ~sup
        mp_edges = np.vstack([eu[mp], ev[mp]])
        x = node_features(emb, n, mp_edges, g.train_recent[mp])
        h = model.encode(x, undirected_index(mp_edges))
        su, sv = eu[sup], ev[sup]
        nr = sampler.sample(su, sv, rng, hard=False)
        nh = sampler.sample(su, sv, rng, hard=True)
        nu = np.concatenate([su[nr >= 0], su[nh >= 0]])
        nv = np.concatenate([nr[nr >= 0], nh[nh >= 0]])
        pos = model.decode(h, torch.from_numpy(su), torch.from_numpy(sv), _dt(g, su, sv))
        neg = model.decode(h, torch.from_numpy(nu), torch.from_numpy(nv), _dt(g, nu, nv))
        loss = bce(pos, torch.ones_like(pos)) + bce(neg, torch.zeros_like(neg))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, {"epochs": epochs, "final_loss": losses[-1], "loss_first": losses[0],
                   "seconds": round(time.time() - t0, 2), "use_graph": use_graph}


@torch.no_grad()
def embed_nodes(model: LinkModel, g: TemporalGraph, emb: np.ndarray, isolated: bool = False) -> torch.Tensor:
    """Node representations over the full training graph, or (isolated=True) as if every node were a
    brand-new filing with no edges."""
    model.eval()
    if isolated:
        edges, recent = np.zeros((2, 0), np.int64), np.zeros(0, bool)
    else:
        edges, recent = g.train, g.train_recent
    return model.encode(node_features(emb, g.n, edges, recent), undirected_index(edges))


@torch.no_grad()
def score_pairs(model: LinkModel, h: torch.Tensor, g: TemporalGraph, u: np.ndarray, v: np.ndarray,
                chunk: int = 200_000) -> np.ndarray:
    out = []
    for i in range(0, len(u), chunk):
        uu, vv = u[i:i + chunk], v[i:i + chunk]
        out.append(model.decode(h, torch.from_numpy(uu), torch.from_numpy(vv), _dt(g, uu, vv)).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)
