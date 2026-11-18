"""Per-family future-citation forecast.

Score(v) = sum over *proxy citers* u of the link odds exp(logit(u, v)) (see `link_demand`). Proxies are the families published in the
`proxy_years` before the cutoff: the best available stand-in for next period's filers. Each proxy is
encoded as a brand-new node (no edges, zero degree features), exactly like a future filing. Only pairs
with priority(v) < priority(u) count. The sum is rescaled to an expected count: the total equals the number
of in-subset citations made in the `horizon` years before the cutoff (a stationarity assumption, so only
the ranking is model-driven).
"""

from __future__ import annotations

import numpy as np
import torch

from oncopatent.gnn.graph import TemporalGraph
from oncopatent.gnn.model import LinkModel, embed_nodes


def proxy_nodes(g: TemporalGraph, pub: np.ndarray, years: float, max_n: int | None = None,
                seed: int = 0) -> np.ndarray:
    """Families published in the `years` before the cutoff (random subsample of `max_n` if set:
    the forecast is rescaled afterwards, so subsampling only adds noise, not bias)."""
    cut = np.datetime64(g.cutoff)
    lo = cut - np.timedelta64(int(years * 365.25), "D")
    idx = np.flatnonzero((pub >= lo) & (pub < cut))
    if max_n and len(idx) > max_n:
        idx = np.sort(np.random.default_rng(seed).choice(idx, size=max_n, replace=False))
    return idx


@torch.no_grad()
def link_demand(model: LinkModel, g: TemporalGraph, emb: np.ndarray, proxies: np.ndarray,
                candidates: np.ndarray, max_pairs: int = 400_000, aggregation: str = "odds") -> np.ndarray:
    """Expected-citation score per candidate v, summed over proxies u.

    `odds` (default): sum_u exp(logit(u, v)). A link model trained against sampled negatives learns
    logit ~ log p(u->v) / q(v|u) + const, so the odds are proportional to the true link rate (q is near
    uniform here) and summing them estimates expected counts. `prob`: sum_u sigmoid(logit). This saturates
    and over-weights topic compatibility relative to popularity.
    Pairs are decoded `max_pairs` at a time (the decoder input is ~1.5 KB per pair) and the candidate
    axis is split when one proxy alone exceeds that."""
    h_c = embed_nodes(model, g, emb)                 # candidates: full training graph
    h_p = embed_nodes(model, g, emb, isolated=True)  # proxies: as brand-new nodes
    h = torch.cat([h_c, h_p])                                     # isolated copy of node i at row g.n + i
    out = np.zeros(len(candidates))
    c_step = min(len(candidates), max_pairs) or 1
    rows = max(1, max_pairs // c_step)
    for c0 in range(0, len(candidates), c_step):
        cs = candidates[c0:c0 + c_step]
        cand_t = torch.from_numpy(cs)
        for i in range(0, len(proxies), rows):
            pu = proxies[i:i + rows]
            uu = np.repeat(g.n + pu, len(cs))
            vv = np.tile(cs, len(pu))
            dt = torch.from_numpy(((np.repeat(g.prio_year[pu], len(cs)) - g.prio_year[vv]) / 10.0)
                                  .astype(np.float32))
            logit = model.decode(h, torch.from_numpy(uu), cand_t.repeat(len(pu)), dt)
            p = (torch.exp(logit.clamp(-30, 30)) if aggregation == "odds" else torch.sigmoid(logit)).numpy()
            valid = g.prio[vv] < np.repeat(g.prio[pu], len(cs))
            out[c0:c0 + len(cs)] += (p * valid).reshape(len(pu), len(cs)).sum(axis=0)
    return out


def embedding_knn_demand(emb: np.ndarray, g: TemporalGraph, proxies: np.ndarray, candidates: np.ndarray,
                         k: int = 50, max_cells: int = 50_000_000) -> np.ndarray:
    """6a-only forecast: how many proxies have v among their top-k earlier-priority cosine neighbours.
    Proxies are processed in blocks of ~`max_cells` similarity entries (exact, per-proxy independent)."""
    ce, cp = emb[candidates], g.prio[candidates]
    k = min(k, len(candidates))
    out = np.zeros(len(candidates))
    step = max(1, max_cells // max(len(candidates), 1))
    for i in range(0, len(proxies), step):
        pr = proxies[i:i + step]
        sim = emb[pr] @ ce.T
        sim[cp[None, :] >= g.prio[pr][:, None]] = -np.inf
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ok = np.take_along_axis(sim, top, axis=1) > -np.inf
        out += np.bincount(top[ok].ravel(), minlength=len(candidates))
    return out


def rescale(score: np.ndarray, total: float) -> np.ndarray:
    s = np.maximum(np.asarray(score, float), 0)
    return s / s.sum() * total if s.sum() > 0 else s


# ---------------------------------------------------------------------------- node-level forecaster
def _age(g: TemporalGraph) -> np.ndarray:
    """Years from priority to the cutoff (decades), a node feature that is safe for known nodes."""
    cut = g.cutoff.year + g.cutoff.dayofyear / 366
    return ((cut - g.prio_year) / 10.0).astype(np.float32)


def _node_x(g: TemporalGraph, emb: np.ndarray | None) -> torch.Tensor:
    from oncopatent.gnn.model import node_features

    e = emb if emb is not None else np.zeros((g.n, 0), np.float32)
    return torch.cat([node_features(e, g.n, g.train, g.train_recent), torch.from_numpy(_age(g))[:, None]], dim=1)


class NodeForecaster(torch.nn.Module):
    """Poisson regression of new incoming citations: encoder (GraphSAGE, MLP twin, or none = GLM on the
    count features) -> log-rate."""

    def __init__(self, in_dim: int, hidden: int, num_layers: int, dropout: float, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "glm":
            self.head = torch.nn.Linear(in_dim, 1)
        else:
            self.enc = LinkModel(in_dim, hidden, num_layers, dropout, use_graph=(kind == "graphsage"))
            self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x if self.kind == "glm" else self.enc.encode(x, edge_index)
        return self.head(h).squeeze(-1)


def received(g: TemporalGraph, cites_cited_idx: np.ndarray, dates: np.ndarray, start, end) -> np.ndarray:
    m = (dates >= np.datetime64(start)) & (dates < np.datetime64(end))
    return np.bincount(cites_cited_idx[m].astype(int), minlength=g.n).astype(np.float32)


def train_node_forecaster(g_past: TemporalGraph, emb: np.ndarray | None, target: np.ndarray, *, kind: str,
                          hidden: int, num_layers: int, dropout: float, lr: float, epochs: int,
                          seed: int, weight_decay: float = 1e-4, val_frac: float = 0.2,
                          patience: int = 30) -> NodeForecaster:
    """Fit on the graph at T0 (nodes known at T0) against citations received in [T0, T0 + horizon).
    Early stopping on the Poisson deviance of a random `val_frac` of the fit nodes (same rule for every kind)."""
    import copy

    from oncopatent.gnn.model import undirected_index

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = _node_x(g_past, emb if kind != "glm" else None)
    ei = undirected_index(g_past.train)
    known = rng.permutation(np.flatnonzero(g_past.known))
    n_val = int(val_frac * len(known))
    va, tr = torch.from_numpy(np.sort(known[:n_val])), torch.from_numpy(np.sort(known[n_val:]))
    y = torch.from_numpy(target)
    model = NodeForecaster(x.shape[1], hidden, num_layers, dropout, kind)
    with torch.no_grad():  # start at the mean rate
        model.head.bias.fill_(float(np.log(max(y[tr].mean().item(), 1e-3))))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.PoissonNLLLoss(log_input=True)
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        model.train()
        loss = loss_fn(model(x, ei)[tr], y[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model(x, ei)[va], y[va])) if n_val else -float(loss)
        if v < best - 1e-5:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_node_forecaster(model: NodeForecaster, g: TemporalGraph, emb: np.ndarray | None,
                            candidates: np.ndarray) -> np.ndarray:
    from oncopatent.gnn.model import undirected_index

    x = _node_x(g, emb if model.kind != "glm" else None)
    return torch.exp(model(x, undirected_index(g.train))).numpy()[candidates].astype(float)
