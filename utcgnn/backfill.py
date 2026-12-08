"""Add expected team B games to saved 14-class runs, for the both-teams score error (no retraining).

Runs saved before Task 2's main error became the score error for both teams,
(|E[A games] − A games| + |E[B games] − B games|) / 2, hold each seed's expected team A games and
P(A wins) but not its 14 probabilities. For every seed, this reruns the saved checkpoint on the same
data and requires it to reproduce the saved P(A wins) and expected team A games (atol 1e-5). Only
then does it add <prefix>_b_games to the prediction CSVs and the three games errors (mae_score,
mae_team_a_games, mae_team_b_games) to metrics.json. Baselines save all 14 probabilities, so they
need no inference.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .experiment import probabilities, split_sessions
from .models import GraphModel
from .score_class import A_GAMES, B_GAMES, CLASS_NAMES, N_SCORES, games_errors

SEEDS = (42, 43, 44, 45, 46)
ATOL = 1e-5
GAMES_KEYS = ('mae_score', 'mae_team_a_games', 'mae_team_b_games')
PLAYER_GRAPH_RUNS = ('main_score_class', 'main_concat_score_class', 'main_mean_score_class')
HETERO_RUNS = tuple((f'hetero_{k}{s}_score_class', k, bool(s)) for s in ('', '_ntrp_weather')
                    for k in ('rgcn', 'sage', 'gat'))


def player_graph_probs(run_dir, kind, groups, seeds=SEEDS):
    """{seed: {split: (sets, 14) probabilities}} from a player-graph 14-class run's checkpoints."""
    out = {}
    for seed in seeds:
        ckpt = torch.load(Path(run_dir) / f'{kind}_seed{seed}.pt', map_location='cpu', weights_only=True)
        model = GraphModel(kind=ckpt['kind'], decoder=ckpt.get('decoder', 'sum'), readout='class')
        model.load_state_dict(ckpt['state_dict'])
        out[seed] = {s: probabilities(model, g, ckpt['mean'], ckpt['scale']) for s, g in groups.items()}
    return out


def hetero_probs(players, matches, run_dir, kind, groups, extra, ntrp, weather, seeds=SEEDS):
    """{seed: {split: (sets, 14) probabilities}} from a player–set 14-class run's checkpoints."""
    from torch_geometric.data import Batch
    from .hetero_data import apply_scaling, build_graphs
    from .hetero_experiment import predict
    from .hetero_models import PlayerSetGNN
    graphs = build_graphs(players, matches, groups, *((ntrp, weather) if extra else ()))
    out = {}
    for seed in seeds:
        ckpt = torch.load(Path(run_dir) / f'{kind}_seed{seed}.pt', map_location='cpu', weights_only=False)
        cfg = ckpt['config']
        model = PlayerSetGNN(cfg['kind'], cfg['hidden'], cfg['layers'], cfg['dropout'], cfg.get('heads', 4),
                             {n: len(f) for n, f in ckpt['node_features'].items()}, readout='class')
        model.load_state_dict(ckpt['state_dict'])
        out[seed] = {s: predict(model, Batch.from_data_list(apply_scaling(g, ckpt['scaling'])))
                     for s, g in graphs.items()}
    return out


def _check(frame, col, values, where):
    """Raise if a saved column exists and differs from the recomputed values by more than ATOL."""
    if col in frame and not np.allclose(frame[col].to_numpy(float), values, rtol=0, atol=ATOL):
        raise RuntimeError(f'Checkpoint inference does not reproduce {where}: {col} '
                           f'(max diff {np.abs(frame[col].to_numpy(float) - values).max():.2e})')


def add_games_columns(run_dir, kind, probs, splits):
    """Verify per-seed (and seed-mean) predictions against the saved CSVs, then add team A/B games columns."""
    run_dir = Path(run_dir)
    for s in splits:
        path = run_dir / f'{s}_predictions.csv'
        frame = pd.read_csv(path)
        named = {f'{kind}_seed{seed}': p[s] for seed, p in probs.items()}
        mean = f'{kind}_seed_mean'
        if f'{mean}_p_a_wins' in frame:
            named[mean] = np.mean(list(named.values()), axis=0)
            saved = [f'{mean}_p[{c}]' for c in CLASS_NAMES]
            if all(c in frame for c in saved) and not np.allclose(frame[saved].to_numpy(float), named[mean],
                                                                   rtol=0, atol=ATOL):
                raise RuntimeError(f'Seed-mean probabilities differ in {path}')
        for name, p in named.items():
            _check(frame, f'{name}_p_a_wins', p[:, :N_SCORES].sum(1), path)
            _check(frame, f'{name}_a_games', p @ A_GAMES, path)
            _check(frame, f'{name}_b_games', p @ B_GAMES, path)
            for col, games in ((f'{name}_a_games', A_GAMES), (f'{name}_b_games', B_GAMES)):
                if col not in frame:  # saved columns are kept as they are
                    frame[col] = p @ games
        frame.to_csv(path, index=False)


def _targets(run_dir, split):
    """Actual team A games and total games per set, from a run's saved predictions file."""
    frame = pd.read_csv(Path(run_dir) / f'{split}_predictions.csv', usecols=['team_a_score', 'team_b_score'])
    a = frame.team_a_score.to_numpy(float)
    return {'a': a, 'games': a + frame.team_b_score.to_numpy(float)}


def _summarize(values):
    """Mean and standard deviation over seeds."""
    return {'mean': float(np.mean(values)), 'std': float(np.std(values))}


def _merge(target, errors, where):
    """Add the games errors to a saved metrics dict; its saved team A error must match the recomputed one."""
    old = target.get('mae_team_a_games')
    if old is not None and abs(old - errors['mae_team_a_games']) > ATOL:
        raise RuntimeError(f'{where}: saved team A error {old} != recomputed {errors["mae_team_a_games"]}')
    target.update({k: v for k, v in errors.items() if k not in target})  # saved values are kept


def refresh_player_graph_metrics(run_dir, probs_by_kind, splits):
    """Add the games errors per seed and their summary to a player-graph run's metrics.json."""
    path = Path(run_dir) / 'metrics.json'
    report = json.loads(path.read_text())
    for kind, probs in probs_by_kind.items():
        m = report['models'][kind]
        for s in splits:
            t = _targets(run_dir, s)
            errs = {seed: games_errors(t, p[s]) for seed, p in probs.items()}
            for seed, e in errs.items():
                _merge(m['per_seed'][str(seed)][s], e, f'{path} {kind} seed {seed} {s}')
            for k in GAMES_KEYS:
                m['class_summary'][s].setdefault(k, _summarize([e[k] for e in errs.values()]))
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def refresh_hetero_metrics(run_dir, probs, splits):
    """Add the games errors per seed and their summary to a player–set run's metrics.json."""
    path = Path(run_dir) / 'metrics.json'
    report = json.loads(path.read_text())
    for s in splits:
        t = _targets(run_dir, s)
        errs = {seed: games_errors(t, p[s]) for seed, p in probs.items()}
        for seed, e in errs.items():
            _merge(report['per_seed'][str(seed)][s], e, f'{path} seed {seed} {s}')
        for k in GAMES_KEYS:
            report['class_summary'][s].setdefault(k, _summarize([e[k] for e in errs.values()]))
        _merge(report['seed_mean_model'][s], games_errors(t, np.mean([p[s] for p in probs.values()], axis=0)),
               f'{path} seed mean {s}')
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def refresh_baselines(run_dir, splits, update_metrics=True):
    """Baselines save all 14 probabilities: add team A/B games columns (and the games errors to metrics.json)."""
    from .score_class_baselines import LABELS as labels
    run_dir = Path(run_dir)
    path = run_dir / 'metrics.json'
    report = json.loads(path.read_text()) if update_metrics else None
    for s in splits:
        csv = run_dir / f'{s}_predictions.csv'
        frame = pd.read_csv(csv)
        t = _targets(run_dir, s)
        for name in ('logistic', 'xgboost'):
            p = frame[[f'{name}_p[{c}]' for c in CLASS_NAMES]].to_numpy(float)
            frame[f'{name}_a_games'], frame[f'{name}_b_games'] = p @ A_GAMES, p @ B_GAMES
            if report is not None:
                e = games_errors(t, p)
                _merge(report['class_rows'][labels[name]][s], e, f'{path} {name} {s}')
                _merge(report['metrics'][name][s], e, f'{path} {name} {s}')
        frame.to_csv(csv, index=False)
    if report is not None:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def backfill_task2(players, matches, root=Path('artifacts'), ntrp=None, weather=None):
    """The Task 2 runs: every split's CSVs and metrics.json."""
    root = Path(root)
    _, groups, _ = split_sessions(players, matches)
    splits = list(groups)
    refresh_baselines(root / 'score_class_baselines', splits)
    for key in PLAYER_GRAPH_RUNS:
        probs = {kind: player_graph_probs(root / key, kind, groups) for kind in ('rgcn', 'sage')}
        for kind, p in probs.items():
            add_games_columns(root / key, kind, p, splits)
        refresh_player_graph_metrics(root / key, probs, splits)
        print('done', key, flush=True)
    for key, kind, extra in HETERO_RUNS:
        probs = hetero_probs(players, matches, root / key, kind, groups, extra, ntrp, weather)
        add_games_columns(root / key, kind, probs, splits)
        refresh_hetero_metrics(root / key, probs, splits)
        print('done', key, flush=True)


def done(run_dir, kind):
    """True if every seed already has team B games in the test predictions."""
    cols = pd.read_csv(Path(run_dir) / 'test_predictions.csv', nrows=0).columns
    return all(f'{kind}_seed{seed}_b_games' in cols for seed in SEEDS)


def backfill_rolling(players, matches, root=Path('artifacts/task3/rolling'), folds=None, ntrp=None,
                     weather_dir='data/la_weather_hourly'):
    """Task 3 rolling folds: the fold test predictions (all that Task 3 reads), from each fold's checkpoints."""
    from .cold_start import ROLLING_FOLDS
    from .data import through_season
    from .hetero_data import load_weather
    for fold in folds or ROLLING_FOLDS:
        m, _ = through_season(matches, {}, fold)
        _, groups, _ = split_sessions(players, m)
        test = {'test': groups['test']}
        weather = load_weather(weather_dir, m.session.unique())
        refresh_baselines(Path(root) / fold / 'score_class_baselines', ['test'], update_metrics=False)
        for key in PLAYER_GRAPH_RUNS:
            for kind in ('rgcn', 'sage'):
                if done(Path(root) / fold / key, kind):
                    continue
                add_games_columns(Path(root) / fold / key, kind, player_graph_probs(Path(root) / fold / key, kind, test),
                                  ['test'])
        for key, kind, extra in HETERO_RUNS:
            if done(Path(root) / fold / key, kind):
                continue
            add_games_columns(Path(root) / fold / key, kind,
                              hetero_probs(players, m, Path(root) / fold / key, kind, test, extra, ntrp, weather),
                              ['test'])
        print('done', fold, flush=True)
