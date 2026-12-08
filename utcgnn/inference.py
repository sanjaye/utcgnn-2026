"""Load trained models and strictly historical state for inference."""
import pandas as pd
import torch

from .data import History
from .models import GraphModel


def load_inference_context(players, matches, checkpoint_path, date, include_flagged):
    """Load a player-graph checkpoint and the history from every game day before `date`.

    Refuses a date on or before the end of the checkpoint's validation season (its weights were
    chosen on those results) and a different player registry or flagged-row policy.
    Returns (history, model, checkpoint)."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if players.player_id.tolist() != checkpoint['player_ids']:
        raise ValueError('Checkpoint player registry differs from input')
    if include_flagged != checkpoint['include_flagged']:
        raise ValueError('Use the same flagged-row policy as training')
    date = pd.Timestamp(date)
    if date <= pd.Timestamp(checkpoint['selection_end']):
        raise ValueError('Prediction must be after validation/model-selection data to avoid weight leakage')

    history = History(players)
    for _, rows in matches[matches.session < date].groupby('session', sort=True):
        history.update(rows)
    # Checkpoints saved before the decoder option existed always used the sum decoder.
    model = GraphModel(kind=checkpoint['kind'], decoder=checkpoint.get('decoder', 'sum'))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return history, model, checkpoint


def predict_teams(history, model, checkpoint, teams):
    """P(team A wins) for each [A1, A2, B1, B2] list of player IDs in `teams`."""
    with torch.no_grad():
        team_indices = torch.tensor(
            [[history.lookup[player_id] for player_id in team] for team in teams],
            dtype=torch.long,
        )
        return torch.sigmoid(
            model(
                (history.features() - checkpoint['mean']) / checkpoint['scale'],
                history.relations(),
                team_indices,
            )
        ).tolist()
