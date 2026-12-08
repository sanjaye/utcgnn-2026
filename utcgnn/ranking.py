"""Ranking evaluation: rank players held out of training by their predicted points.

From the milestone report: hold out a subset of players from training entirely, rank them at test
time by their predicted total games, and correlate that with their actual ranking.

Points. In every set, each player receives the games their side won (6-4: the winners get 6, the
losers 4). The ladder ranks players by cumulative points.

Model. Only the best Task 2 model, the player–set R-GCN predicting team A's share of games
(base features, 5 seeds, the Task 2 settings). Predicted points in a set = the predicted share of
the player's side × the games in that set; seeds are averaged.

Hold-out, per draw (5 draws × 10 players):
- Players are drawn from the test-season players with 5+ test sets, 2 from each fifth of the
  ladder (career points before the test season), so each draw spans the ladder.
- Before the test season, every appearance of a held-out player is replaced by a "ghost" ID that
  never accumulates history (data.FrozenHistory) and has no edges to past sets. Their sets stay in
  the data, so partners and opponents keep their history, but those sets are left out of the
  training loss and out of the validation MAE used to choose the epoch.
- The model is retrained from scratch on that data. In the test season the held-out players play
  under their own IDs with no history and build it up week by week, like real newcomers.

Ground truth and measures (test season 2026 Jul–Dec):
- Main: test-season points. Spearman ρ between predicted and actual points among the 10 held-out
  players, averaged over draws. Also points per game played (removes attendance).
- Placement: every test-season player ranked by predicted test-season points (held-out model);
  the held-out players' mean |predicted rank − actual rank|.
- Secondary, career ladder: actual points before the season + test-season points (predicted
  or actual). Past points are the recorded tally, never a model input.
- References: ranking by games played alone (a 50/50 split of every set, i.e. attendance) and the
  normal Task 2 R-GCN, which saw the same players' full history.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import SLOTS, season_splits

ROOT = Path('artifacts/ranking')
SEEDS = (42, 43, 44, 45, 46)
GHOST = '{}~ghost'


def player_points(matches):
    """Per player: points (games their side won), games played and sets in these matches."""
    rows = []
    for _, r in matches.iterrows():
        games = r.team_a_score + r.team_b_score
        for i, c in enumerate(SLOTS):
            rows.append((r[c], r.team_a_score if i < 2 else r.team_b_score, games))
    df = pd.DataFrame(rows, columns=['player_id', 'points', 'games'])
    return df.groupby('player_id').agg(points=('points', 'sum'), games_played=('games', 'sum'),
                                       sets=('points', 'size'))


def predicted_points(matches, share):
    """Per player: predicted points = their side's predicted share × games, summed over their sets.

    share: Series of team A's predicted share indexed by match_id.
    """
    rows = []
    for _, r in matches.iterrows():
        games = r.team_a_score + r.team_b_score
        p = float(share.loc[r.match_id])
        for i, c in enumerate(SLOTS):
            rows.append((r[c], (p if i < 2 else 1 - p) * games))
    return pd.DataFrame(rows, columns=['player_id', 'predicted']).groupby('player_id').predicted.sum()


def draws(matches, n_draws=5, per_fifth=2, seed=2026, min_sets=5):
    """Stratified hold-out groups: per_fifth players from each fifth of the pre-season career ladder."""
    test = season_splits(matches)[-1]
    in_test = player_points(matches[matches.season == test])
    eligible = in_test[in_test.sets >= min_sets].index
    past = player_points(matches[matches.season != test]).points.reindex(eligible).fillna(0)
    fifths = pd.qcut(past.rank(method='first'), 5, labels=False)
    out = []
    for d in range(n_draws):
        rng = np.random.default_rng(seed + d)
        chosen = [str(p) for q in range(5) for p in rng.choice(sorted(fifths[fifths == q].index), per_fifth, replace=False)]
        out.append(sorted(chosen))
    return out


def ghost(players, matches, chosen):
    """Before the test season, each chosen player's appearances become their ghost ID."""
    test = season_splits(matches)[-1]
    alias = {p: GHOST.format(p) for p in chosen}
    m = matches.copy()
    before = m.season != test
    for c in SLOTS:
        m.loc[before, c] = m.loc[before, c].map(lambda p: alias.get(p, p))
    extra = players[players.player_id.isin(chosen)].copy()
    extra['player_id'] = extra.player_id.map(alias)
    return pd.concat([players, extra], ignore_index=True), m, sorted(alias.values())


# 14-class Task 2 models the evaluation can hold players out of: name -> spec. key = the folder of
# the saved Task 2 run (full-history reference); family 'ps' = player–set graph, 'pg' = player graph.
MODELS = {
    **{f'ps_{k}{"_nw" if extra else ""}': {'family': 'ps', 'kind': k, 'extra': extra,
                                          'key': f'hetero_{k}{"_ntrp_weather" if extra else ""}_score_class',
                                          'label': f'Player–set {n}{" + NTRP + weather" if extra else ""}, 14-class'}
       for k, n in (('rgcn', 'R-GCN'), ('sage', 'GraphSAGE'), ('gat', 'GATv2')) for extra in (False, True)},
    **{f'pg_{k}_{dec}': {'family': 'pg', 'kind': k, 'decoder': dec,
                         'key': 'main_score_class' if dec == 'sum' else f'main_{dec}_score_class',
                         'label': f'Player-graph {n}{"" if dec == "sum" else f" ({dec} decoder)"}, 14-class'}
       for k, n in (('rgcn', 'R-GCN'), ('sage', 'GraphSAGE')) for dec in ('sum', 'concat', 'mean')},
}


def train_heldout(spec, players, matches, ghosts, out, seeds=SEEDS, ntrp_file='data/player_usta_ratings.xlsx',
                  weather_dir='data/la_weather_hourly'):
    """Retrain one 14-class Task 2 model with the ghosts frozen; save seed-averaged test probabilities.

    Sets with a ghost get the ignored label (-100) in the cross-entropy and are left out of the
    validation class log loss that chooses the epoch.
    """
    import torch
    from .experiment import probabilities, split_sessions, train_graph
    from .score_class import CLASS_NAMES, class_targets
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _, groups, _ = split_sessions(players, matches, frozen=ghosts)
    targets = class_targets(matches, groups)
    by_id = matches.set_index('match_id')
    ghost_set = set(ghosts)
    masked = {s: by_id.loc[targets[s]['ids'], SLOTS].isin(ghost_set).any(axis=1).to_numpy()
              for s in ('train', 'validation')}
    train_labels = np.where(masked['train'], -100, targets['train']['label'])
    val_keep = ~masked['validation']
    if not val_keep.any():
        raise ValueError('Every validation set has a held-out player; the epoch cannot be chosen')
    probs, selected = [], {}
    if spec['family'] == 'ps':
        from torch_geometric.data import Batch
        from .hetero_data import apply_scaling, build_graphs, fit_scaling, load_ntrp, load_weather, node_features
        from .hetero_experiment import predict, train_one
        extra = ()
        if spec['extra']:  # a ghost has no rating (unknown in training); the real ID keeps theirs
            extra = (load_ntrp(ntrp_file, players.player_id.tolist()), load_weather(weather_dir, matches.session.unique()))
        graphs = build_graphs(players, matches, groups, *extra, frozen=ghosts)
        scaling = fit_scaling(graphs['train'])
        batches = {s: Batch.from_data_list(apply_scaling(graphs[s], scaling)) for s in graphs}
        score = {'kind': 'class', 'validation': targets['validation'], 'val_mask': val_keep,
                 'train': {'label': torch.tensor(train_labels)}}
        sizes = {t: len(f) for t, f in node_features(spec['extra'], spec['extra']).items()}
        for seed in seeds:
            model, best_epoch, trace = train_one(spec['kind'], batches, seed, 200, 32, 4, .1, .005, 1e-3,
                                                 torch.device('cpu'), score, 4, sizes)
            selected[seed] = best_epoch
            probs.append(predict(model, batches['test']))
            pd.DataFrame(trace).to_csv(out / f'seed{seed}_training.csv', index=False)
    else:
        session_labels, i = [], 0
        for s in groups['train']:
            session_labels.append(torch.tensor(train_labels[i:i + len(s.ids)]))
            i += len(s.ids)
        score = {'kind': 'class', 'train': session_labels, 'validation': targets['validation']['label'],
                 'val_mask': val_keep}
        for seed in seeds:
            model, mean, scale, best_epoch, trace = train_graph(spec['kind'], groups['train'], groups['validation'],
                                                                60, seed, spec['decoder'], score)
            selected[seed] = best_epoch
            probs.append(probabilities(model, groups['test'], mean, scale))
            pd.DataFrame(trace).to_csv(out / f'seed{seed}_training.csv', index=False)
    mean_probs = np.mean(probs, axis=0)
    t = targets['test']
    pd.DataFrame({'match_id': t['ids'], 'session': t['session'],
                  **{f'p[{c}]': mean_probs[:, k] for k, c in enumerate(CLASS_NAMES)}}).to_csv(
        out / 'test_predictions.csv', index=False)
    info = {'model': spec['label'], 'selected_epochs': selected,
            'masked_sets': {s: int(v.sum()) for s, v in masked.items()},
            'train_sets': int(len(train_labels)), 'validation_sets': int(len(val_keep))}
    (out / 'training.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def run_draw(players, matches, model, d, chosen, root=ROOT, seeds=SEEDS):
    """Retrain `model` with draw d's `chosen` players held out (as ghosts) and save its test predictions
    to <root>/<model>/draw_<d>/. Skipped if that draw is already saved with the same players."""
    out = Path(root) / model / f'draw_{d}'
    done = out / 'chosen.json'
    if done.exists() and json.loads(done.read_text())['chosen'] == chosen and (out / 'test_predictions.csv').exists():
        return
    p2, m2, ghosts = ghost(players, matches, chosen)
    train_heldout(MODELS[model], p2, m2, ghosts, out, seeds)
    done.write_text(json.dumps({'chosen': chosen, 'ghosts': ghosts}, indent=2) + '\n')


def expected_points(matches, probs):
    """Per player: expected points from 14-class probabilities, summed over their sets.

    probs: DataFrame indexed by match_id with the 14 p[...] columns. Team A's expected points in a
    set are sum_k P_k × A games_k and team B's sum_k P_k × B games_k: no actual set length is used.
    """
    from .score_class import A_GAMES, B_GAMES, CLASS_NAMES
    p = probs.loc[matches.match_id, [f'p[{c}]' for c in CLASS_NAMES]].to_numpy(float)
    ea, eb = p @ A_GAMES, p @ B_GAMES
    rows = [(pid, ea[i] if j < 2 else eb[i]) for i, ids in enumerate(matches[SLOTS].to_numpy())
            for j, pid in enumerate(ids)]
    return pd.DataFrame(rows, columns=['player_id', 'predicted']).groupby('player_id').predicted.sum()


def _probs(path, prefix=''):
    """The 14 class probabilities of a predictions file, renamed p[...] and indexed by match_id."""
    from .score_class import CLASS_NAMES
    frame = pd.read_csv(path).set_index('match_id')
    return frame[[f'{prefix}p[{c}]' for c in CLASS_NAMES]].set_axis([f'p[{c}]' for c in CLASS_NAMES], axis=1)


def _rho(x, y):
    """Spearman rho, or None with fewer than 3 values or no variation."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(spearmanr(x, y).statistic) if len(x) > 2 and x.std() > 0 and y.std() > 0 else None


METRICS = ('rho_points', 'rho_per_set', 'rho_all_players', 'rank_error', 'points_error', 'career_rank_error')


def _measures(p, actual, past, chosen, per_set=True):
    """Ranking measures for one draw. p: predicted test-season points per player; actual: their
    points and sets; past: points before the test season; chosen: the held-out players.
    Rank and career-rank errors are the mean absolute difference in place among all players."""
    a = actual.loc[chosen]
    rank_all, true_rank = p.rank(ascending=False), actual.points.rank(ascending=False)
    career_pred, career_true = (past + p).rank(ascending=False), (past + actual.points).rank(ascending=False)
    return {'rho_points': _rho(p.loc[chosen], a.points),
            'rho_per_set': _rho(p.loc[chosen] / a.sets, a.points / a.sets) if per_set else None,
            'rho_all_players': _rho(p, actual.points),
            'rank_error': float((rank_all.loc[chosen] - true_rank.loc[chosen]).abs().mean()),
            'points_error': float((p.loc[chosen] - a.points).abs().mean()),
            'career_rank_error': float((career_pred.loc[chosen] - career_true.loc[chosen]).abs().mean())}


def evaluate(matches, plan, models, root=ROOT):
    """Score every model and draw; plan = [(draw, chosen)], models = MODELS keys."""
    test = season_splits(matches)[-1]
    tm = matches[matches.season == test]
    actual = player_points(tm)
    before = matches[matches.season != test]
    past = player_points(before).points.reindex(actual.index).fillna(0)
    # Attendance only: every set worth the training seasons' average points per player per set.
    attendance = actual.sets * player_points(before).points.sum() / player_points(before).sets.sum()
    report = {'test_season': test, 'players_ranked': int(len(actual)), 'models': {}, 'attendance': {}}
    att = [dict(draw=d, **_measures(attendance, actual, past, chosen, per_set=False)) for d, chosen in plan]
    report['attendance'] = {'per_draw': att, 'summary': _summary(att)}
    for name in models:
        spec = MODELS[name]
        full = expected_points(tm, _probs(Path('artifacts') / spec['key'] / 'test_predictions.csv',
                                          f"{spec['kind']}_seed_mean_")).reindex(actual.index)
        held, fullh = [], []
        for d, chosen in plan:
            pred = expected_points(tm, _probs(Path(root) / name / f'draw_{d}' / 'test_predictions.csv'))
            held.append(dict(draw=d, chosen=chosen, **_measures(pred.reindex(actual.index), actual, past, chosen)))
            fullh.append(dict(draw=d, **_measures(full, actual, past, chosen)))
        report['models'][name] = {'label': spec['label'], 'held_out': {'per_draw': held, 'summary': _summary(held)},
                                  'full_history': {'per_draw': fullh, 'summary': _summary(fullh)}}
    (Path(root) / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def _summary(rows):
    """Mean and standard deviation of each METRICS value over draws (None values skipped)."""
    out = {}
    for k in METRICS:
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = {'mean': float(np.mean(v)) if v else None, 'std': float(np.std(v)) if v else None}
    return out


def markdown(report):
    """Markdown for reports/ranking_tables.md: the summary table, per-draw results, held-out players."""
    cell = lambda m, d=3: '—' if m['mean'] is None else f"{m['mean']:.{d}f} ± {m['std']:.{d}f}"
    head = ['| Ranking by | ρ, points (10 held-out) | ρ, points per set (10 held-out) | Rank error, held-out (of '
            f"{report['players_ranked']}) | ρ, points (all players) | Points error, held-out | Career rank error, held-out |",
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    row = lambda lab, s: (f"| {lab} | {cell(s['rho_points'])} | {cell(s['rho_per_set'])} | {cell(s['rank_error'], 1)} | "
                          f"{cell(s['rho_all_players'])} | {cell(s['points_error'], 1)} | {cell(s['career_rank_error'], 1)} |")
    lines = list(head)
    for m in report['models'].values():
        lines.append(row(f"{m['label']}, players held out", m['held_out']['summary']))
        lines.append(row(f"{m['label']}, full history (Task 2 model)", m['full_history']['summary']))
    lines.append(row('Sets played only (attendance)', report['attendance']['summary']))
    per = ['| Model | Draw | ρ points: held out / full history | ρ per set: held out / full history | Rank error: held out / full history |',
           '| --- | ---: | --- | --- | --- |']
    f = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
    for m in report['models'].values():
        for h, fh in zip(m['held_out']['per_draw'], m['full_history']['per_draw']):
            per.append(f"| {m['label']} | {h['draw']} | {f(h['rho_points'])} / {f(fh['rho_points'])} | "
                       f"{f(h['rho_per_set'])} / {f(fh['rho_per_set'])} | {f(h['rank_error'], 1)} / {f(fh['rank_error'], 1)} |")
    draws = ['| Draw | Held-out players |', '| ---: | --- |'] + [
        f"| {r['draw']} | {', '.join(r['chosen'])} |" for r in next(iter(report['models'].values()))['held_out']['per_draw']]
    return '\n'.join(lines) + '\n\nPer draw:\n\n' + '\n'.join(per) + '\n\nHeld-out players:\n\n' + '\n'.join(draws)
