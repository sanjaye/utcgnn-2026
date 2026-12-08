"""Compact dense R-GCN and GraphSAGE for a club-sized graph; no PyG required."""
import torch
from torch import nn

# How two partners' final-layer embeddings (dimension d = hidden) become one team embedding.
#   'sum'    : z_team = z_1 + z_2                    (original; partner order cannot matter)
#   'concat' : z_team = ReLU(W [z_1 ; z_2] + b), W is d x 2d (separate weights per partner
#              slot; the ReLU lets the team embedding depend on how the partners combine)
#   'mean'   : z_team = ReLU(W (z_1 + z_2)/2 + b), W is d x d (average pooling, so partner
#              order cannot matter; nonlinear in the pooled embedding)
DECODERS = ('sum', 'concat', 'mean')


class GraphModel(nn.Module):
    """Player-graph GNN: a 2-layer encoder over players, then a team decoder.

    Encoder (`kind`): each layer computes ReLU(W_self x + sum_r W_r A_r x).
        'rgcn'  two relations, teammate and opponent, each with its own W_r (R-GCN)
        'sage'  one relation, the unweighted mean over all earlier partners and opponents (GraphSAGE)
    Decoder: partners' embeddings are combined by `decoder` (see DECODERS above), then
        readout='binary'  one logit, w^T z_A - w^T z_B (Task 1, and Task 2 as a game share)
        readout='class'   14 logits: 7 A-wins scores, then 7 B-wins scores (Task 2, 14 classes)
    """
    def __init__(self, features=5, hidden=16, kind='rgcn', decoder='sum', readout='binary', n_scores=7):
        super().__init__()
        if kind not in ['rgcn', 'sage']:
            raise ValueError(kind)
        if decoder not in DECODERS:
            raise ValueError(decoder)
        self.kind = kind
        self.decoder = decoder
        self.self_layers = nn.ModuleList([nn.Linear(features,hidden),nn.Linear(hidden,hidden)])
        self.rel_layers = nn.ModuleList([
            nn.ModuleList([nn.Linear(size,hidden,bias=False) for _ in range(2 if kind=='rgcn' else 1)])
            for size in [features,hidden]])
        if decoder == 'concat':
            # Concat decoder only: maps the 2d concatenation of both partners back to d.
            # Created only for this decoder, so 'sum' models keep their original parameters
            # (and random initialization), and older checkpoints still load.
            self.pair = nn.Linear(2*hidden,hidden)
        elif decoder == 'mean':
            # Mean decoder only: transforms the d-dimensional average of both partners.
            self.pair = nn.Linear(hidden,hidden)
        # Proposal decoder w^T(z_A-z_B); fix its intercept to zero for team symmetry.
        self.team_score = nn.Linear(hidden,1,bias=False)
        # readout='class' (Task 2 as 14 classes, utcgnn/score_class.py): g([z_A ; z_B]) gives the 7
        # A-wins scores and g([z_B ; z_A]) the 7 B-wins scores, as in the player–set GNN, so listing
        # the teams the other way round maps every class to its mirror class. Created only for this
        # readout, so binary models keep their parameters and random initialization.
        if readout not in ('binary','class'):
            raise ValueError(readout)
        self.readout = readout
        if readout == 'class':
            self.class_head = nn.Sequential(nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Linear(hidden,n_scores))

    def encode(self, x, relations):
        """(players, features) features and (2, players, players) relations -> (players, hidden)."""
        if self.kind == 'sage':
            # Equal-weight unique neighbors; erase relation labels for comparison.
            adjacency = (relations.sum(0)>0).to(x.dtype)
            relations = (adjacency/adjacency.sum(1,keepdim=True).clamp(min=1)).unsqueeze(0)
        for own, transforms in zip(self.self_layers,self.rel_layers):
            x = torch.relu(own(x) + sum(layer(relations[i] @ x) for i,layer in enumerate(transforms)))
        return x

    def team_embedding(self, z1, z2):
        """Combine two partners' (..., d) embeddings into one (..., d) team embedding."""
        if self.decoder == 'sum':
            # Sum: symmetric in z1 and z2, so listing partners in either order gives the same team.
            return z1 + z2
        if self.decoder == 'mean':
            # Mean: average pooling is symmetric in z1 and z2, so partner order cannot matter.
            # The ReLU makes the team score nonlinear in the pooled embedding (for example,
            # diminishing returns), but the pair still enters only through z1 + z2, so it
            # cannot tell two average players from one strong and one weak player with the
            # same mean.
            return torch.relu(self.pair((z1+z2)/2))
        # Concat: [z1 ; z2] is (..., 2d), and the linear layer maps it back to (..., d).
        # z1 and z2 get different weights, so swapping partners can change the prediction.
        # The ReLU makes the team score a nonlinear function of the pair: without it, this
        # layer followed by the linear team_score would collapse to a^T z1 + c^T z2 (a
        # slot-weighted sum), unable to represent how two partners interact.
        return torch.relu(self.pair(torch.cat([z1,z2],dim=-1)))

    def forward(self, x, relations, teams):
        """Logits for each set in `teams`: (sets,) for 'binary', (sets, 14) for 'class'."""
        # teams holds player indices [A1, A2, B1, B2] per set; h is (sets, 4, d).
        h = self.encode(x,relations)[teams]
        team_a = self.team_embedding(h[:,0],h[:,1])
        team_b = self.team_embedding(h[:,2],h[:,3])
        if getattr(self,'readout','binary') == 'class':
            return torch.cat([self.class_head(torch.cat([team_a,team_b],-1)),
                              self.class_head(torch.cat([team_b,team_a],-1))],-1)
        # The same decoder scores both teams and the logits are subtracted, so for either
        # decoder P(A beats B) = 1 - P(B beats A). Partner-order invariance holds for 'sum'
        # and 'mean', not for 'concat'.
        return (self.team_score(team_a)-self.team_score(team_b)).squeeze(-1)
