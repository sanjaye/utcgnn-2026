"""Task 3: how well the Task 1 and Task 2 models predict sets with cold-start players.

Two cold-start definitions, reported separately (a set counts if ANY of its four players qualifies):
    no_history     the player has no earlier set (their first game day)
    first_3_days   the player is on one of their first three game days (includes no_history)
History only updates after a whole game day, so all sets on a player's first day are no_history.

The 2026 Jul-Dec test season has no new players, so Task 3 uses two other test beds. Neither
changes the Task 1/2 splits, models or artifacts.

A. Rolling folds (real new players). scripts/task3_rolling_folds.sh retrains every model with
   `--through-season S` for S = 2024-Jul-Dec ... 2026-Jan-Jun, so S is the test season and the
   season before it is validation. `rolling` pools each fold's test predictions and scores the
   cold-start sets, with sets of established players (3+ earlier game days) in the same seasons
   as the reference.

B. Simulated new players (the Task 1/2 models). For each draw, a random group of test-season
   players gets a fresh ID for all their test-season sets, so every model sees a player with no
   history (Elo 1500, neutral rates, no graph edges or past-set nodes); their USTA NTRP rating is
   kept. The GNNs are the saved Task 1/2 checkpoints; the baselines are refit on the same data,
   whose training and validation seasons are unchanged (checked: their validation predictions
   must match the saved ones). The reference is the same sets predicted with full history, by the
   saved Task 1/2 predictions. Caveat: the chosen players' earlier seasons were in training.

Metrics: Task 1 log loss (primary), accuracy, ROC-AUC; Task 2 (14-class models) the score error for
both teams, (|E[A games] - A games| + |E[B games] - B games|) / 2 (primary), each team's error, and
the winner metrics. GNN rows are the mean ± std over 5 seeds of the metric; baselines are single runs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .data import SLOTS, season_splits, snapshots
from .experiment import feature_differences, metrics, probabilities, split_sessions, symmetric_classifier
from .models import GraphModel

ROOT = Path('artifacts/task3')
SEEDS = (42, 43, 44, 45, 46)
GROUPS = ('no_history', 'first_3_days', 'established')
GROUP_LABELS = {'no_history': 'No history (first game day)', 'first_3_days': 'First 3 game days',
                'established': 'Established (3+ earlier game days)'}
ROLLING_FOLDS = ('2024-Jul-Dec', '2025-Jan-Jun', '2025-Jul-Dec', '2026-Jan-Jun')
KINDS = (('rgcn', 'R-GCN'), ('sage', 'GraphSAGE'), ('gat', 'GATv2'))
PG = 'GNN: player graph'
PS = 'GNN: player–set graph'
NW = '+ NTRP + weather'


def _seeds(directory, column):
    """Prediction sources over the 5 seeds: (directory key, column)."""
    return [(directory.format(seed=s), column.format(seed=s)) for s in SEEDS]


# Player-graph Task 2 runs (`train --task score`), one folder per decoder.
PG_SCORE_KEYS = {'sum': 'main_score', 'concat': 'main_concat_score', 'mean': 'main_mean_score'}
# (model, architecture, features, [(directory key, prediction column), ...])
TASK1_MODELS = [
    ('Cumulative games won', 'Baseline', 'base', [('train_sum_seed42', 'historical_games')]),
    ('Doubles Elo', 'Baseline', 'base', [('train_sum_seed42', 'elo')]),
    ('Logistic regression', 'Baseline', 'base', [('train_sum_seed42', 'tabular')]),
    ('XGBoost', 'Baseline', 'base', [('xgboost', 'xgboost')]),
    *[(name + ('' if dec == 'sum' else f' ({dec} decoder)'), PG, 'base', _seeds(f'train_{dec}_seed{{seed}}', kind))
      for dec in ('sum', 'concat', 'mean') for kind, name in (('rgcn', 'R-GCN'), ('sage', 'GraphSAGE'))],
    *[(name, PS, feats, _seeds(f'hetero_{kind}{suffix}', f'{kind}_seed{{seed}}'))
      for suffix, feats in (('', 'base'), ('_ntrp_weather', NW)) for kind, name in KINDS],
]
# Share-model list, kept for reference only: Task 2 is reported with the 14-class models (TASK2_MODELS).
TASK2_SHARE_MODELS = [
    ('Constant 0.5', 'Baseline', 'share (binomial)', 'base', [('score_baselines', 'constant')]),
    ('Logistic regression', 'Baseline', 'share (binomial)', 'base', [('score_baselines', 'logistic')]),
    ('XGBoost', 'Baseline', 'share (binomial)', 'base', [('xgboost_score', 'xgboost')]),
    ('Logistic regression (multinomial)', 'Baseline', '14-class score', NW,
     [('score_class_baselines', 'logistic_share')]),
    ('XGBoost', 'Baseline', '14-class score', NW, [('score_class_baselines', 'xgboost_share')]),
    *[(name + ('' if dec == 'sum' else f' ({dec} decoder)'), PG, 'share (binomial)', 'base',
       _seeds(PG_SCORE_KEYS[dec], f'{kind}_seed{{seed}}'))
      for dec in ('sum', 'concat', 'mean') for kind, name in (('rgcn', 'R-GCN'), ('sage', 'GraphSAGE'))],
    *[(name, PS, 'share (binomial)', 'base', _seeds(f'hetero_{kind}_score', f'{kind}_seed{{seed}}'))
      for kind, name in KINDS],
    *[(name, PS, '14-class score', NW,
       _seeds(f'hetero_{kind}_ntrp_weather_score_class', f'{kind}_seed{{seed}}_share')) for kind, name in KINDS],
]
# Player-graph 14-class runs (`train --task score-class`), one folder per decoder.
PG_CLASS_KEYS = {'sum': 'main_score_class', 'concat': 'main_concat_score_class', 'mean': 'main_mean_score_class'}
# Task 2 = the 14-class models (trained on class log loss). Each source is (directory key, column prefix):
# the files hold <prefix>_a_games and <prefix>_b_games (expected team A and B games) and <prefix>_p_a_wins,
# or the 14 <prefix>_p[...] probabilities they are computed from.
TASK2_MODELS = [
    ('Logistic regression (multinomial)', 'Baseline', '14-class score', NW, [('score_class_baselines', 'logistic')]),
    ('XGBoost', 'Baseline', '14-class score', NW, [('score_class_baselines', 'xgboost')]),
    *[(name + ('' if dec == 'sum' else f' ({dec} decoder)'), PG, '14-class score', 'base',
       _seeds(PG_CLASS_KEYS[dec], f'{kind}_seed{{seed}}'))
      for dec in ('sum', 'concat', 'mean') for kind, name in (('rgcn', 'R-GCN'), ('sage', 'GraphSAGE'))],
    *[(name, PS, '14-class score', feats, _seeds(f'hetero_{kind}{suffix}_score_class', f'{kind}_seed{{seed}}'))
      for suffix, feats in (('', 'base'), ('_ntrp_weather', NW)) for kind, name in KINDS],
]


def task1_path(key):
    """Directory of the saved Task 1/2 run for a directory key (5-seed player-graph runs live in seed_check)."""
    if key.startswith('train_'):
        _, dec, seed = key.split('_')
        seed = int(seed.removeprefix('seed'))
        if seed == 42:
            return Path('artifacts/main' if dec == 'sum' else f'artifacts/main_{dec}')
        return Path('artifacts/seed_check') / f"{'train' if dec == 'sum' else dec}_seed{seed}"
    return Path('artifacts') / key


# ---------------------------------------------------------------- experience and set groups

def experience(matches, only=None):
    """Per set: the fewest earlier sets and earlier game days among its players.

    only: restrict to these player IDs (others count as fully established). Counts use strictly
    earlier dates, matching the models' session-causal history.
    """
    sets, days, rows = {}, {}, []
    for session, g in matches.groupby('session', sort=True):
        for match_id, *ids in g[['match_id', *SLOTS]].itertuples(index=False):
            ids = [p for p in ids if only is None or p in only]
            rows.append((match_id, session, min((sets.get(p, 0) for p in ids), default=np.inf),
                         min((days.get(p, 0) for p in ids), default=np.inf)))
        for p in g[SLOTS].to_numpy().ravel():
            sets[p] = sets.get(p, 0) + 1
        for p in set(g[SLOTS].to_numpy().ravel()):
            days[p] = days.get(p, 0) + 1
    out = pd.DataFrame(rows, columns=['match_id', 'session', 'min_sets', 'min_days']).set_index('match_id')
    out['no_history'] = out.min_sets == 0
    out['first_3_days'] = out.min_days < 3
    out['established'] = ~out.first_3_days
    return out


# ---------------------------------------------------------------- per-set losses and metrics

def _targets(frame):
    """Labels from a predictions CSV: team_a_win (Task 1) or team A and B games and the winner (Task 2)."""
    if 'team_a_score' in frame:
        a, b = frame.team_a_score.to_numpy(float), frame.team_b_score.to_numpy(float)
        return {'a': a, 'b': b, 'won': (a > b).astype(int)}
    return {'y': frame.team_a_win.to_numpy(int)}


def _column(frame, col, task):
    """Task 1: P(A wins). Task 2: (sets, 3) = expected team A games, P(A wins), expected team B games,
    from a 14-class prefix."""
    if task == 1:
        return frame[col].to_numpy(float)
    from .score_class import A_GAMES, B_GAMES, CLASS_NAMES, N_SCORES
    probs = [f'{col}_p[{c}]' for c in CLASS_NAMES]
    saved = [f'{col}_a_games', f'{col}_p_a_wins', f'{col}_b_games']
    if all(c in frame for c in saved):
        return frame[saved].to_numpy(float)
    if all(c in frame for c in probs):
        p = frame[probs].to_numpy(float)
        return np.column_stack([p @ A_GAMES, p[:, :N_SCORES].sum(1), p @ B_GAMES])
    raise ValueError(f'No expected team A and B games for {col}')


def score(task, t, p):
    """Metrics on one set group: Task 1 from P(A wins) p; Task 2 from p = (sets, 3) columns
    (expected A games, P(A wins), expected B games), as returned by _column."""
    p = np.asarray(p, float)
    if task == 1:
        m = metrics(t['y'], p)
        brier = float(np.mean((p - t['y']) ** 2)) if len(p) else None
        return {**{k: m[k] for k in ('n', 'log_loss', 'accuracy', 'roc_auc')}, 'brier': brier}
    keys = ('mae_score', 'mae_team_a_games', 'mae_team_b_games', 'a_games_spearman', 'winner_accuracy',
            'winner_auc', 'win_log_loss')
    if len(p) == 0:
        return {'n': 0, **dict.fromkeys(keys)}
    a_games, p_win, b_games, won = p[:, 0], p[:, 1], p[:, 2], t['won']
    # Expected games need no set length; P(A wins) is the sum of the 7 A-wins class probabilities.
    m = metrics(won, p_win)
    a_err, b_err = np.abs(a_games - t['a']), np.abs(b_games - t['b'])
    return {'n': len(p), 'mae_score': float(((a_err + b_err) / 2).mean()),
            'mae_team_a_games': float(a_err.mean()), 'mae_team_b_games': float(b_err.mean()),
            'a_games_spearman': float(spearmanr(a_games, t['a']).statistic) if len(p) > 2 and a_games.std() > 0 else None,
            'winner_accuracy': m['accuracy'], 'winner_auc': m['roc_auc'], 'win_log_loss': m['log_loss']}


def per_set_loss(task, t, p):
    """The primary metric per set (its mean is the metric): log loss for Task 1; for Task 2 the score error
    for both teams, (|E[A games] − A games| + |E[B games] − B games|) / 2."""
    p = np.asarray(p, float)
    if task == 1:
        q = np.clip(p, 1e-7, 1 - 1e-7)
        return -(t['y'] * np.log(q) + (1 - t['y']) * np.log(1 - q))
    return (np.abs(p[:, 0] - t['a']) + np.abs(p[:, 2] - t['b'])) / 2


def summarize(task, t, columns):
    """Mean ± std over seeds of each metric; columns: one prediction array per seed."""
    runs = [score(task, t, p) for p in columns]
    out = {'n': runs[0]['n'], 'seeds': len(runs)}
    for k in runs[0]:
        if k == 'n':
            continue
        values = [r[k] for r in runs if r[k] is not None]
        out[k] = {'mean': float(np.mean(values)) if values else None,
                  'std': float(np.std(values)) if len(values) > 1 else None}
    return out


def blocked_bootstrap(diff, sessions, n=4000, seed=0):
    """Session-blocked bootstrap of mean(diff): (share of resamples < 0, 2.5% and 97.5% quantiles)."""
    diff, sessions = np.asarray(diff, float), np.asarray(sessions)
    keys = np.unique(sessions)
    if len(keys) < 2:
        return None
    blocks = [diff[sessions == k] for k in keys]
    sums, counts = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n, len(keys)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return {'better_share': float((means < 0).mean()), 'ci95': [float(np.quantile(means, .025)),
                                                                 float(np.quantile(means, .975))],
            'mean_diff': float(diff.mean()), 'sessions': len(keys)}


# ---------------------------------------------------------------- A. rolling folds

def _read(path, columns):
    """Read a CSV and check it has `columns`."""
    frame = pd.read_csv(path)
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError(f'{path} lacks columns {missing}')
    return frame


def evaluate_tables(task, models, frames, groups, sessions):
    """Score every model on every set group.

    frames[key] holds a predictions DataFrame aligned to the same set order for every key
    (rows = pooled sets); groups[name] is a boolean mask over those rows.
    """
    t = _targets(frames[next(iter(frames))])
    result = {}
    for entry in models:
        name, arch, *rest, sources = entry
        cols = [_column(frames[key], col, task) for key, col in sources]
        label = ' | '.join([name, arch, *rest])
        result[label] = {'model': name, 'architecture': arch, 'details': rest, 'seeds': len(cols),
                         'loss': np.mean([per_set_loss(task, t, c) for c in cols], axis=0)}
        for g, mask in groups.items():
            result[label][g] = summarize(task, {k: v[mask] for k, v in t.items()}, [c[mask] for c in cols])
    for g, mask in groups.items():  # best model vs each other model on this group, session-blocked
        best = min(result, key=lambda k: result[k][g][_primary(task)]['mean'])
        for label, r in result.items():
            r.setdefault('vs_best', {})[g] = (None if label == best else
                                              blocked_bootstrap(result[best]['loss'][mask] - r['loss'][mask],
                                                                sessions[mask]))
            r.setdefault('is_best', {})[g] = label == best
    for r in result.values():
        del r['loss']
    return result


def _primary(task):
    """Main metric: log loss for Task 1, the both-teams score error for Task 2 (lower is better)."""
    return 'log_loss' if task == 1 else 'mae_score'


def rolling(players, matches, root=ROOT / 'rolling', folds=ROLLING_FOLDS):
    """Approach A: pool the fold test predictions and score the cold-start groups."""
    backfill_rolling(players, matches, root, folds)
    exp = experience(matches)
    out = {'folds': {}, 'tasks': {}}
    for task, models in ((1, TASK1_MODELS), (2, TASK2_MODELS)):
        keys = sorted({key for *_, sources in models for key, _ in sources})
        pooled = {}
        for fold in folds:
            fold_frames = {}
            for key in keys:
                cols = [c for *_, sources in models for k, c in sources if k == key] if task == 1 else []
                fold_frames[key] = _read(Path(root) / fold / key / 'test_predictions.csv', cols)
            ids = fold_frames[keys[0]].match_id
            for key, frame in fold_frames.items():
                if not frame.match_id.equals(ids):
                    raise ValueError(f'Set order differs in {fold}/{key}')
                pooled.setdefault(key, []).append(frame.assign(fold=fold))
            if task == 1:
                e = exp.loc[ids]
                out['folds'][fold] = {'sets': len(ids), **{g: int(e[g].sum()) for g in GROUPS},
                                      'new_players': int(len(set(matches[matches.season == fold][SLOTS].to_numpy().ravel())
                                                             - set(matches[matches.session < e.session.min()][SLOTS]
                                                                   .to_numpy().ravel())))}
        frames = {k: pd.concat(v, ignore_index=True) for k, v in pooled.items()}
        e = exp.loc[frames[keys[0]].match_id]
        groups = {g: e[g].to_numpy() for g in GROUPS}
        out['tasks'][str(task)] = evaluate_tables(task, models, frames, groups, e.session.astype(str).to_numpy())
    root = Path(root)
    (root / 'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    return out


def _hetero_class_probs(players, matches, run_dir, kind, extra, ntrp, weather, groups=None):
    """Test-season 14-class probabilities per seed from a saved player–set run's checkpoints."""
    from torch_geometric.data import Batch
    from .hetero_data import apply_scaling, build_graphs
    from .hetero_experiment import predict
    from .hetero_models import PlayerSetGNN
    if groups is None:
        _, groups, _ = split_sessions(players, matches)
    graphs = build_graphs(players, matches, {'test': groups['test']}, *((ntrp, weather) if extra else ()))['test']
    out = {}
    for seed in SEEDS:
        ckpt = torch.load(Path(run_dir) / f'{kind}_seed{seed}.pt', map_location='cpu', weights_only=False)
        cfg = ckpt['config']
        model = PlayerSetGNN(cfg['kind'], cfg['hidden'], cfg['layers'], cfg['dropout'], cfg.get('heads', 4),
                             {n: len(f) for n, f in ckpt['node_features'].items()}, readout='class')
        model.load_state_dict(ckpt['state_dict'])
        out[seed] = predict(model, Batch.from_data_list(apply_scaling(graphs, ckpt['scaling'])))
    return out


def _class_columns(prefix, probs):
    """Prediction-file columns derived from (sets, 14) probabilities: P(A wins), share, A and B games."""
    from .score_class import A_GAMES, B_GAMES, N_SCORES, expected_share
    return {f'{prefix}_p_a_wins': probs[:, :N_SCORES].sum(1), f'{prefix}_share': expected_share(probs),
            f'{prefix}_a_games': probs @ A_GAMES, f'{prefix}_b_games': probs @ B_GAMES}


def backfill_rolling(players, matches, root=ROOT / 'rolling', folds=ROLLING_FOLDS,
                     ntrp_file='data/player_usta_ratings.xlsx', weather_dir='data/la_weather_hourly'):
    """Add per-seed expected team A and B games to fold 14-class runs saved before those columns existed
    (utcgnn/backfill.py: checkpoint inference, checked against the saved P(A wins) and team A games)."""
    from . import backfill
    from .hetero_data import load_ntrp
    if all(backfill.done(Path(root) / f / key, kind) for f in folds
           for key, kind in [*((k, kd) for k in backfill.PLAYER_GRAPH_RUNS for kd in ('rgcn', 'sage')),
                             *((k, kd) for k, kd, _ in backfill.HETERO_RUNS)]):
        return
    backfill.backfill_rolling(players, matches, root, folds, load_ntrp(ntrp_file, players.player_id.tolist()),
                              weather_dir)


# ---------------------------------------------------------------- B. simulated new players

ALIAS = '{}~new'


def relabel(players, matches, chosen, season):
    """Give each chosen player a fresh ID for all their `season` sets (a registered newcomer)."""
    alias = {p: ALIAS.format(p) for p in chosen}
    m = matches.copy()
    in_season = m.season == season
    for c in SLOTS:
        m.loc[in_season, c] = m.loc[in_season, c].map(lambda p: alias.get(p, p))
    extra = players[players.player_id.isin(chosen)].copy()
    extra['player_id'] = extra.player_id.map(alias)
    return pd.concat([players, extra], ignore_index=True), m, alias


def _player_graph_predictions(players, matches, out):
    """Elo / logistic / cumulative games (refit) and the saved player-graph checkpoints, on the test season."""
    _, groups, _ = split_sessions(players, matches)
    test = groups['test']
    labels = np.concatenate([s.y.numpy() for s in groups['train']])
    tabular = symmetric_classifier(np.concatenate([feature_differences(s) for s in groups['train']]), labels)
    points = symmetric_classifier(np.concatenate([s.points for s in groups['train']])[:, None], labels)
    base = {'match_id': [i for s in test for i in s.ids],
            'session': [str(s.session.date()) for s in test for _ in s.ids],
            'team_a_win': np.concatenate([s.y.numpy() for s in test]).astype(int)}
    baselines = {'elo': np.concatenate([s.elo for s in test]),
                 'tabular': tabular.predict_proba(np.concatenate([feature_differences(s) for s in test]))[:, 1],
                 'historical_games': points.predict_proba(np.concatenate([s.points for s in test])[:, None])[:, 1]}
    for dec in ('sum', 'concat', 'mean'):
        for seed in SEEDS:
            key = f'train_{dec}_seed{seed}'
            cols = dict(baselines) if key == 'train_sum_seed42' else {}
            for kind in ('rgcn', 'sage'):
                ckpt = torch.load(task1_path(key) / f'{kind}.pt', map_location='cpu', weights_only=True)
                model = GraphModel(kind=ckpt['kind'], decoder=ckpt.get('decoder', 'sum'))
                model.load_state_dict(ckpt['state_dict'])
                cols[kind] = probabilities(model, test, ckpt['mean'], ckpt['scale'])
            (out / key).mkdir(parents=True, exist_ok=True)
            pd.DataFrame({**base, **cols}).to_csv(out / key / 'test_predictions.csv', index=False)


def _player_graph_score_predictions(players, matches, out):
    """The saved player-graph Task 2 checkpoints (`train --task score`) on the test season."""
    from .score import score_targets
    _, groups, _ = split_sessions(players, matches)
    t = score_targets(matches, {'test': groups['test']})['test']
    for key in PG_SCORE_KEYS.values():
        cols = {'match_id': t['ids'], 'session': t['session'], 'team_a_score': t['a'].astype(int),
                'team_b_score': (t['games'] - t['a']).astype(int), 'share': t['share']}
        for kind in ('rgcn', 'sage'):
            for seed in SEEDS:
                ckpt = torch.load(task1_path(key) / f'{kind}_seed{seed}.pt', map_location='cpu', weights_only=True)
                model = GraphModel(kind=ckpt['kind'], decoder=ckpt.get('decoder', 'sum'))
                model.load_state_dict(ckpt['state_dict'])
                cols[f'{kind}_seed{seed}'] = probabilities(model, groups['test'], ckpt['mean'], ckpt['scale'])
        (out / key).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_csv(out / key / 'test_predictions.csv', index=False)


def _player_graph_class_predictions(players, matches, out):
    """The saved player-graph 14-class checkpoints (`train --task score-class`) on the test season."""
    from .score import score_targets
    _, groups, _ = split_sessions(players, matches)
    t = score_targets(matches, {'test': groups['test']})['test']
    for key in PG_CLASS_KEYS.values():
        cols = {'match_id': t['ids'], 'session': t['session'], 'team_a_score': t['a'].astype(int),
                'team_b_score': (t['games'] - t['a']).astype(int), 'share': t['share']}
        for kind in ('rgcn', 'sage'):
            for seed in SEEDS:
                ckpt = torch.load(task1_path(key) / f'{kind}_seed{seed}.pt', map_location='cpu', weights_only=True)
                model = GraphModel(kind=ckpt['kind'], decoder=ckpt.get('decoder', 'sum'), readout='class')
                model.load_state_dict(ckpt['state_dict'])
                cols.update(_class_columns(f'{kind}_seed{seed}',
                                           probabilities(model, groups['test'], ckpt['mean'], ckpt['scale'])))
        (out / key).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_csv(out / key / 'test_predictions.csv', index=False)


def _hetero_predictions(players, matches, out, ntrp, weather):
    """The saved player–set checkpoints (Task 1, Task 2 share, Task 2 14-class) on the test season."""
    from torch_geometric.data import Batch
    from .hetero_data import apply_scaling, build_graphs
    from .hetero_experiment import predict
    from .hetero_models import PlayerSetGNN
    from .score import score_targets
    from .score_class import expected_share
    _, groups, _ = split_sessions(players, matches)
    test = {'test': groups['test']}
    t = score_targets(matches, test)['test']
    graphs = {False: build_graphs(players, matches, test)['test'],
              True: build_graphs(players, matches, test, ntrp, weather)['test']}
    for kind, _ in KINDS:
        for suffix, extra, task in (('', False, 'win'), ('_ntrp_weather', True, 'win'),
                                    ('_score_class', False, 'score_class'), ('_ntrp_weather_score_class', True, 'score_class')):
            key = f'hetero_{kind}{suffix}'
            cols = {'match_id': t['ids'], 'session': t['session']}
            if task == 'win':
                cols['team_a_win'] = np.concatenate([s.y.numpy() for s in groups['test']]).astype(int)
            else:
                cols.update(team_a_score=t['a'].astype(int), team_b_score=(t['games'] - t['a']).astype(int),
                            share=t['share'])
            for seed in SEEDS:
                ckpt = torch.load(task1_path(key) / f'{kind}_seed{seed}.pt', map_location='cpu', weights_only=False)
                cfg = ckpt['config']
                model = PlayerSetGNN(cfg['kind'], cfg['hidden'], cfg['layers'], cfg['dropout'], cfg.get('heads', 4),
                                     {n: len(f) for n, f in ckpt['node_features'].items()},
                                     readout='class' if task == 'score_class' else 'binary')
                model.load_state_dict(ckpt['state_dict'])
                batch = Batch.from_data_list(apply_scaling(graphs[extra], ckpt['scaling']))
                p = predict(model, batch)
                if task == 'score_class':
                    cols.update(_class_columns(f'{kind}_seed{seed}', p))
                else:
                    cols[f'{kind}_seed{seed}'] = p
            (out / key).mkdir(parents=True, exist_ok=True)
            pd.DataFrame(cols).to_csv(out / key / 'test_predictions.csv', index=False)


def _baseline_runs(players, matches, audit, out, ntrp, weather):
    """Refit the XGBoost and Task 2 baselines; their training/validation data are the Task 1/2 ones."""
    from .score import run_score_baselines
    from .score_class_baselines import run_score_class_baselines
    from .xgboost_baseline import run_xgboost, run_xgboost_score
    run_xgboost(players, matches, audit, out / 'xgboost', log_path=None)
    run_xgboost_score(players, matches, audit, out / 'xgboost_score', log_path=None)
    run_score_baselines(players, matches, audit, out / 'score_baselines', log_path=None)
    run_score_class_baselines(players, matches, audit, out / 'score_class_baselines', ntrp, weather, log_path=None)
    # The refit is only valid if it reproduces the saved models: same validation predictions.
    for key, cols in (('xgboost', ['xgboost']), ('xgboost_score', ['xgboost']),
                      ('score_baselines', ['constant', 'logistic']),
                      ('score_class_baselines', ['logistic_share', 'xgboost_share'])):
        new = pd.read_csv(out / key / 'validation_predictions.csv')
        old = pd.read_csv(task1_path(key) / 'validation_predictions.csv')
        if not (new.match_id.equals(old.match_id) and np.allclose(new[cols], old[cols], rtol=0, atol=1e-6)):
            raise RuntimeError(f'Refit {key} does not reproduce the saved Task 1/2 model')


def simulate(players, matches, audit, draws=5, n_players=10, seed=2026, root=ROOT / 'simulated',
             ntrp_file='data/player_usta_ratings.xlsx', weather_dir='data/la_weather_hourly', check=True):
    """Approach B: erase the history of random test-season players and rescore every model."""
    from .hetero_data import load_ntrp, load_weather
    season = season_splits(matches)[-1]
    root = Path(root)
    weather = load_weather(weather_dir, matches.session.unique())
    ntrp = load_ntrp(ntrp_file, players.player_id.tolist())
    if check:  # inference from checkpoints must reproduce the saved Task 1/2 test predictions
        _check_reproduction(players, matches, root / 'check', ntrp, weather)
    pool = sorted(set(matches[matches.season == season][SLOTS].to_numpy().ravel()))
    plan = []
    for d in range(draws):
        chosen = sorted(np.random.default_rng(seed + d).choice(pool, n_players, replace=False).tolist())
        out = root / f'draw_{d}'
        done = out / 'chosen.json'
        plan.append((d, chosen))
        if done.exists() and json.loads(done.read_text())['chosen'] == chosen:
            gnn_keys = {k for *_, src in TASK2_MODELS for k, _ in src if k != 'score_class_baselines'}
            if not all((out / k / 'test_predictions.csv').exists() and
                       any(c.endswith('_b_games') for c in pd.read_csv(out / k / 'test_predictions.csv', nrows=0))
                       for k in gnn_keys):
                p2, m2, _ = relabel(players, matches, chosen, season)  # models added after this draw ran
                ntrp2 = np.vstack([ntrp, ntrp[[players.player_id.tolist().index(p) for p in chosen]]])
                _player_graph_class_predictions(p2, m2, out)
                _hetero_predictions(p2, m2, out, ntrp2, weather)
            continue
        p2, m2, alias = relabel(players, matches, chosen, season)
        ntrp2 = np.vstack([ntrp, ntrp[[players.player_id.tolist().index(p) for p in chosen]]])
        _player_graph_predictions(p2, m2, out)
        _player_graph_class_predictions(p2, m2, out)
        _hetero_predictions(p2, m2, out, ntrp2, weather)
        _baseline_runs(p2, m2, audit, out, ntrp2, weather)
        done.write_text(json.dumps({'season': season, 'chosen': chosen, 'alias': alias}, indent=2) + '\n')
    return evaluate_simulation(players, matches, plan, season, root)


def _check_reproduction(players, matches, out, ntrp, weather):
    """Rerun every saved checkpoint on unchanged data and require the saved test predictions
    (atol 1e-5), so the simulated-newcomer runs are known to use the same models."""
    _player_graph_predictions(players, matches, out)
    _player_graph_class_predictions(players, matches, out)
    _hetero_predictions(players, matches, out, ntrp, weather)
    for models in (TASK1_MODELS, TASK2_MODELS):
        for *_, sources in models:
            for key, col in sources:
                if not (out / key).exists():
                    continue  # refit baselines are checked against validation instead
                new = pd.read_csv(out / key / 'test_predictions.csv')
                old = pd.read_csv(task1_path(key) / 'test_predictions.csv')
                shared = [c for c in (col, f'{col}_p_a_wins', f'{col}_share', f'{col}_a_games', f'{col}_b_games')
                  if c in new and c in old]
                if not shared or not (new.match_id.equals(old.match_id) and
                                      np.allclose(new[shared], old[shared], rtol=0, atol=1e-5)):
                    raise RuntimeError(f'Checkpoint inference does not reproduce {key}/{col}')


def evaluate_simulation(players, matches, plan, season, root):
    """Pool the draws: each model on the simulated players' sets, with history erased vs full history."""
    out = {'season': season, 'draws': [], 'tasks': {}}
    for task, models in ((1, TASK1_MODELS), (2, TASK2_MODELS)):
        keys = sorted({key for *_, sources in models for key, _ in sources})
        erased, full, masks, sessions = {k: [] for k in keys}, {k: [] for k in keys}, [], []
        for d, chosen in plan:
            _, m2, alias = relabel(players, matches, chosen, season)
            e = experience(m2, only=set(alias.values()))
            for key in keys:
                new = pd.read_csv(root / f'draw_{d}' / key / 'test_predictions.csv')
                full_dir = root / 'check' / key if (root / 'check' / key).exists() else task1_path(key)
                old = pd.read_csv(full_dir / 'test_predictions.csv').set_index('match_id').loc[new.match_id]
                erased[key].append(new)
                full[key].append(old.reset_index())
            ids = erased[keys[0]][-1].match_id
            g = e.loc[ids]
            masks.append(g[['no_history', 'first_3_days']].to_numpy())
            sessions.append((f'{d}:' + g.session.astype(str)).to_numpy())
            if task == 1:
                out['draws'].append({'draw': d, 'chosen': chosen, 'no_history_sets': int(g.no_history.sum()),
                                     'first_3_days_sets': int(g.first_3_days.sum())})
        masks, sessions = np.vstack(masks), np.concatenate(sessions)
        groups = {'no_history': masks[:, 0], 'first_3_days': masks[:, 1]}
        cat = lambda frames: {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
        out['tasks'][str(task)] = {
            'erased': evaluate_tables(task, models, cat(erased), groups, sessions),
            'full': evaluate_tables(task, models, cat(full), groups, sessions)}
    (Path(root) / 'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    return out


# ---------------------------------------------------------------- Markdown tables

def _cell(m, digits=4, bold=False):
    """'mean ± std' text for a summarized metric, bold for the best row; '—' when missing."""
    if m is None or m.get('mean') is None:
        return '—'
    text = f"{m['mean']:.{digits}f}" + (f" ± {m['std']:.{digits}f}" if m.get('std') is not None else '')
    return f'**{text}**' if bold else text


def _bootstrap_cell(b, task):
    """'share of resamples where the best model wins [95% CI of the difference]', or 'best'."""
    if b is None:
        return 'best'
    unit = '' if task == 1 else ' games'
    return f"{b['better_share']:.0%} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]{unit}"


def rolling_tables(summary):
    """Markdown for approach A: sets and newcomers per fold, then the Task 1 and Task 2 tables."""
    lines = ['| Test season (fold) | Sets | New players | No-history sets | First-3-days sets | Established sets |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for fold, f in summary['folds'].items():
        lines.append(f"| {fold} | {f['sets']} | {f['new_players']} | {f['no_history']} | {f['first_3_days']} | "
                     f"{f['established']} |")
    total = {k: sum(f[k] for f in summary['folds'].values())
             for k in ('sets', 'new_players', 'no_history', 'first_3_days', 'established')}
    lines.append(f"| **Pooled** | {total['sets']} | {total['new_players']} | {total['no_history']} | "
                 f"{total['first_3_days']} | {total['established']} |")
    text = '\n'.join(lines)
    for task in ('1', '2'):
        text += '\n\n' + _task_table(int(task), summary['tasks'][task], GROUPS)
    return text


def _task_table(task, rows, groups, reference=None, ref_label='Full history'):
    """One Markdown table: each model's primary metric per set group and its bootstrap comparison
    with the best model; `reference` adds a column (for B, the same model with full history)."""
    p = _primary(task)
    metric = 'log loss' if task == 1 else 'score error, both teams'
    head = ['Model', 'Architecture', *(['Formulation'] if task == 2 else []), 'Features', 'Seeds']
    for g in groups:
        head += [f'{GROUP_LABELS[g]}: {metric}']
        if reference is not None:
            head += [f'{GROUP_LABELS[g]}: {ref_label.lower()}']
        head += [f'{GROUP_LABELS[g]}: best is better in [95% CI]']
    n = {g: next(iter(rows.values()))[g]['n'] for g in groups}
    lines = [f"Task {task}, {'P(team A wins)' if task == 1 else 'expected team A and B games (14-class models)'}; "
             + ', '.join(f'{GROUP_LABELS[g]} n = {n[g]}' for g in groups) + '.', '',
             '| ' + ' | '.join(head) + ' |', '| ' + ' | '.join(['---'] * (len(head) - sum(1 for h in head if ':' in h))
                                                             + ['---:'] * sum(1 for h in head if ':' in h)) + ' |']
    for label, r in rows.items():
        cells = [r['model'], r['architecture'], *r['details'], str(r['seeds'])]
        for g in groups:
            cells.append(_cell(r[g][p], bold=r['is_best'][g]))
            if reference is not None:
                cells.append(_cell(reference[label][g][p]))
            cells.append(_bootstrap_cell(r['vs_best'][g], task))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def simulation_tables(summary):
    """Markdown for approach B: the draws, then Task 1 and 2 tables with history erased vs full."""
    lines = ['| Draw | Players with erased history | No-history sets | First-3-days sets |', '| ---: | --- | ---: | ---: |']
    for d in summary['draws']:
        lines.append(f"| {d['draw']} | {', '.join(d['chosen'])} | {d['no_history_sets']} | {d['first_3_days_sets']} |")
    text = '\n'.join(lines)
    for task in ('1', '2'):
        t = summary['tasks'][task]
        text += '\n\n' + _task_table(int(task), t['erased'], ('no_history', 'first_3_days'), reference=t['full'])
    return text


METRIC_LABELS = {
    1: (('accuracy', 'Accuracy', max), ('roc_auc', 'ROC-AUC', max), ('brier', 'Brier', min),
        ('log_loss', 'Log loss', min)),
    2: (('mae_score', 'Score error, both teams', min), ('mae_team_a_games', 'MAE, team A games', min),
        ('mae_team_b_games', 'MAE, team B games', min), ('a_games_spearman', 'Team A games ρ', max),
        ('winner_accuracy', 'Winner accuracy', max), ('winner_auc', 'Winner AUC', max),
        ('win_log_loss', 'Win log loss', min)),
}


def metrics_table(task, rows, group):
    """Every metric for one set group; bold = best in the column (GNN rows are 5-seed means)."""
    specs = METRIC_LABELS[task]
    value = lambda r, k: (r[group][k] or {}).get('mean')
    best = {k: f(v for v in (value(r, k) for r in rows.values()) if v is not None) for k, _, f in specs}
    head = ['Model', 'Architecture', *(['Formulation'] if task == 2 else []), 'Features', *(lab for _, lab, _ in specs)]
    lines = ['| ' + ' | '.join(head) + ' |',
             '| ' + ' | '.join(['---'] * (len(head) - len(specs)) + ['---:'] * len(specs)) + ' |']
    for r in rows.values():
        cells = [r['model'], r['architecture'].replace('GNN: ', ''), *r['details']]
        for k, _, _ in specs:
            v = value(r, k)
            cells.append('—' if v is None else (f'**{v:.3f}**' if abs(v - best[k]) < 1e-12 else f'{v:.3f}'))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def all_metrics_tables(rolling_summary=None, simulated_summary=None):
    """Markdown: one table per (task, approach, group) with accuracy, AUC and the other metrics."""
    note = {1: 'A coin flip scores accuracy ≈ 0.5, ROC-AUC 0.5, Brier 0.25, log loss 0.693.',
            2: ('14-class models only. Score error, both teams: (|E[A games] − A games| + |E[B games] − B games|) '
                '/ 2, in games per team (primary; no set length needed). MAE, team A / B games: each team alone. '
                'Team A games ρ: Spearman between expected and actual team A games. Winner '
                'metrics use P(team A wins) = the sum of the 7 A-wins class probabilities (secondary).')}
    out = []
    sources = [('A. Rolling folds (real new players)', rolling_summary, None, GROUPS),
               ('B. Simulated new players, history erased', simulated_summary, 'erased', ('no_history', 'first_3_days'))]
    for task in (1, 2):
        out.append(f"### Task {task}: {'who wins the set' if task == 1 else 'set score (14 classes)'}\n\n{note[task]}\n")
        for title, summary, key, groups in sources:
            if summary is None:
                continue
            rows = summary['tasks'][str(task)]
            rows = rows[key] if key else rows
            for g in groups:
                n = next(iter(rows.values()))[g]['n']
                out.append(f'**{title}: {GROUP_LABELS[g]} (n = {n})**\n\n{metrics_table(task, rows, g)}\n')
    return '\n'.join(out)
