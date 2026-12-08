"""PyTorch Geometric R-GCN, GraphSAGE and GATv2 on the player–set graph (see hetero_data.py).

Forward pass for one batch of match-date graphs:
    1. Input layers: one Linear + ReLU per node type, mapping every node to `hidden` numbers.
    2. Message passing, `layers` times. Information flows player -> past_set -> player,
       and player -> target. Targets send nothing.
         rgcn: RGCNConv on the homogeneous view, one weight matrix per edge type; each
               edge type is averaged separately, then the results are summed with a
               self term.
         sage: HeteroConv with one SAGEConv per edge type, results summed per node type.
         gat:  HeteroConv with one GATv2Conv per edge type, results summed per node type,
               plus a per-node-type self term W_self x. Each edge type has its own attention,
               so a player weights its won_by and lost_by past sets separately (e.g. by
               recency, which past-set nodes carry as weeks_before) instead of a plain mean.
               GATv2Conv uses only neighbors, so the self term keeps a node's own features,
               which matters for cold-start players with no incoming edges. Attention
               dropout is 0: a random attention mask would differ between a target's real
               and swapped copies and break the exact swap symmetry during training.
    3. Swap readout: each target exists as a real copy (h) and a swapped copy (h~),
       and logit = f(h) - f(h~), with the same small MLP f for both. Listing the teams
       the other way round exchanges h and h~, so the logit flips sign and
       P(A wins) = 1 - P(B wins) for any weights.
       readout='class' (Task 2 as 14 classes, utcgnn/score_class.py) replaces f with g, which
       reads both copies: A-wins logits g([h, h~]) and B-wins logits g([h~, h]), so swapping
       the teams maps every class to its mirror class.
"""
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, HeteroConv, RGCNConv, SAGEConv

from .hetero_data import EDGE_TYPES, NODE_FEATURES, NODE_TYPES

KINDS = ('rgcn', 'sage', 'gat')
READOUTS = ('binary', 'class')


class PlayerSetGNN(nn.Module):
    """Player–set GNN: input layers, `layers` message-passing layers of `kind`, swap readout.

    kind 'rgcn', 'sage' or 'gat'; hidden is the embedding size; dropout is applied between
    message-passing layers; heads is used by 'gat' only. feature_sizes overrides the input size
    per node type (for --extra-features). readout 'binary' gives one logit per set (Task 1, or
    Task 2 as a game share); 'class' gives 2 * n_scores logits (Task 2, 14 classes).
    """
    def __init__(self, kind='rgcn', hidden=32, layers=4, dropout=0.1, heads=4, feature_sizes=None,
                 readout='binary', n_scores=7):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        if readout not in READOUTS:
            raise ValueError(readout)
        self.kind, self.dropout, self.readout = kind, dropout, readout
        # Stage 1: per-node-type input layers (player 5, past_set 5, target 2 -> hidden by
        # default; feature_sizes overrides these when extra features are appended).
        sizes = feature_sizes or {t: len(NODE_FEATURES[t]) for t in NODE_TYPES}
        self.encoders = nn.ModuleDict({t: nn.Linear(sizes[t], hidden) for t in NODE_TYPES})
        # Stage 2: message-passing layers.
        if kind == 'rgcn':
            self.convs = nn.ModuleList([
                RGCNConv(hidden, hidden, num_relations=len(EDGE_TYPES), aggr='mean') for _ in range(layers)])
        elif kind == 'sage':
            self.convs = nn.ModuleList([
                HeteroConv({et: SAGEConv((hidden, hidden), hidden) for et in EDGE_TYPES}, aggr='sum')
                for _ in range(layers)])
        else:
            # Heads are averaged (concat=False), so every layer still outputs `hidden` numbers.
            # Self-loops are undefined here: every edge type joins two different node types.
            self.convs = nn.ModuleList([
                HeteroConv({et: GATv2Conv((hidden, hidden), hidden, heads=heads, concat=False,
                                          add_self_loops=False, dropout=0.0) for et in EDGE_TYPES}, aggr='sum')
                for _ in range(layers)])
            self.self_terms = nn.ModuleList([
                nn.ModuleDict({t: nn.Linear(hidden, hidden, bias=False) for t in NODE_TYPES}) for _ in range(layers)])
        # Stage 3: f, shared by the real and swapped copies of every target. For readout='class'
        # it is g, which reads both copies together and gives one logit per set score.
        if readout == 'binary':
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        else:
            self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_scores))

    def _paired_mask(self, x, role):
        """Dropout keep-mask for target rows, identical for each real copy and its swapped copy.

        Sharing the mask keeps f(h) - f(h~) exactly antisymmetric during training too.
        """
        keep = (torch.rand_like(x) >= self.dropout).to(x.dtype)
        keep[role == 1] = keep[role == 0]  # rows are aligned: k-th real <-> k-th swapped
        return keep / (1 - self.dropout)

    def _drop(self, x_dict, role):
        """Dropout on every node type during training; targets share a mask with their swapped copy."""
        if not self.training or self.dropout == 0:
            return x_dict
        out = {t: nn.functional.dropout(x, self.dropout, True) for t, x in x_dict.items() if t != 'target'}
        out['target'] = x_dict['target'] * self._paired_mask(x_dict['target'], role)
        return out

    def encode(self, data):
        """Final embeddings for every node type after all message-passing layers."""
        role = data['target'].role
        x_dict = {t: torch.relu(self.encoders[t](data[t].x)) for t in NODE_TYPES}
        edge_index_dict = {et: data[et].edge_index for et in EDGE_TYPES}
        if self.kind == 'rgcn':
            # RGCNConv works on one node set with an edge-type id per edge, so stack the
            # node types and offset each edge type's indices into that combined set.
            sizes = [x_dict[t].size(0) for t in NODE_TYPES]
            offsets = dict(zip(NODE_TYPES, torch.tensor([0] + sizes[:-1]).cumsum(0).tolist()))
            edge_index = torch.cat([
                edge_index_dict[(s, r, d)] + torch.tensor([[offsets[s]], [offsets[d]]], device=role.device)
                for s, r, d in EDGE_TYPES], dim=1)
            edge_type = torch.cat([
                torch.full((edge_index_dict[et].size(1),), i, dtype=torch.long, device=role.device)
                for i, et in enumerate(EDGE_TYPES)])
        for i, conv in enumerate(self.convs):
            if self.kind == 'rgcn':
                x = conv(torch.cat([x_dict[t] for t in NODE_TYPES]), edge_index, edge_type)
                x_dict = dict(zip(NODE_TYPES, torch.relu(x).split(sizes)))
            elif self.kind == 'sage':
                x_dict = {t: torch.relu(x) for t, x in conv(x_dict, edge_index_dict).items()}
            else:
                out = conv(x_dict, edge_index_dict)
                x_dict = {t: torch.relu(out[t] + self.self_terms[i][t](x_dict[t])) for t in NODE_TYPES}
            if i < len(self.convs) - 1:
                x_dict = self._drop(x_dict, role)
        return x_dict

    def forward(self, data):
        """Logit of P(listed side A wins) for every target set, in graph and row order.

        readout='class': (sets, 2 * n_scores) logits, the A-wins scores g([h, h~]) followed by
        the B-wins scores g([h~, h]); a softmax over the row gives the class probabilities.
        """
        role = data['target'].role
        h = self.encode(data)['target']
        real, swapped = h[role == 0], h[role == 1]
        if self.readout == 'class':
            # Swapping the teams exchanges real and swapped, which exchanges the two halves.
            return torch.cat([self.head(torch.cat([real, swapped], 1)), self.head(torch.cat([swapped, real], 1))], 1)
        # Stage 3: f(h) - f(h~), the real copy minus its swapped copy.
        return (self.head(real) - self.head(swapped)).squeeze(-1)
