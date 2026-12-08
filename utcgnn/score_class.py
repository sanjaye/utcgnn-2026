"""Task 2 as 14-class classification: who wins the set and with which score.

Every set ends in one of 7 winner–loser scores (SET_SCORES). Class k < 7 is "team A wins
with SET_SCORES[k]" and class 7 + k is "team B wins with SET_SCORES[k]". The player–set GNN
(hetero_models.PlayerSetGNN with readout='class') scores the A-wins classes as g([h, h~]) and
the B-wins classes as g([h~, h]), so listing the teams the other way round maps every class
to its mirror class: P(A wins s | A vs B) = P(B wins s | B vs A) for any weights.

Metrics per split, from the 14 class probabilities P:
    class_log_loss   multi-class log loss (the training loss and epoch-selection metric)
    class_accuracy   the most likely class is the exact result
    within_one       the most likely class has the right winner and each team's games are
                     within one of the actual games (e.g. 6-3 for an actual 6-4)
    rps              ranked probability score (secondary metric, lower is better): classes are
                     ordered from team A's best to worst result by A's share of games (A 6-0, A 6-1,
                     ..., A 7-6, B 7-6, ..., B 6-0) and RPS = mean over sets of
                     sum_k (CDF_pred_k - CDF_actual_k)^2 / 13, so near misses cost less than far ones
    win_*            P(A wins) = sum of the 7 A-wins probabilities, scored as in Task 1
    mae_games, ρ     the expected game share sum_k P_k * a_k / (a_k + b_k), scored with the
                     binomial Task 2 metrics (utcgnn/score.py), so rows are comparable
    mae_score        score error, both teams (Task 2's main error): per set
                     (|E[team A games] - team A games| + |E[team B games] - team B games|) / 2,
                     in games per team; needs no set length
    mae_team_a_games |E[team A games] - team A games| (and mae_team_b_games for team B)

Player points: a player's points in a set are the games their team won. Each player's predicted
points over a split are summed over the sets they played, from each date's prediction (made with
the results before that date): expected points use the class probabilities, top-score points the
single most likely class. Neither uses the actual number of games in the set. Spearman rho between
predicted and actual points is reported over every player in the split (points_rho) and over
players with at least MIN_SETS sets (points_rho_min_sets).
"""
import numpy as np

import pandas as pd

from .experiment import metrics
from .score import MIN_SETS, _spearman, evaluate_score, flat, score_targets, summarize

SET_SCORES = [(6, 0), (6, 1), (6, 2), (6, 3), (6, 4), (7, 5), (7, 6)]
N_SCORES = len(SET_SCORES)
N_CLASSES = 2 * N_SCORES
CLASS_NAMES = [f'A {w}-{l}' for w, l in SET_SCORES] + [f'B {w}-{l}' for w, l in SET_SCORES]
# Team A and team B games for each class.
A_GAMES = np.array([w for w, _ in SET_SCORES] + [l for _, l in SET_SCORES], dtype=float)
B_GAMES = np.array([l for _, l in SET_SCORES] + [w for w, _ in SET_SCORES], dtype=float)
A_SHARE = A_GAMES / (A_GAMES + B_GAMES)
# Class k listed one way is class MIRROR_CLASSES[k] with the teams swapped.
MIRROR_CLASSES = np.r_[N_SCORES:N_CLASSES, 0:N_SCORES]
# Class indices from team A's best to worst result (decreasing A share), for the RPS.
ORDINAL = np.r_[0:N_SCORES, N_CLASSES - 1:N_SCORES - 1:-1]
CLASS_METRICS = ('class_log_loss', 'rps', 'class_accuracy', 'within_one', 'win_accuracy', 'win_roc_auc',
                 'win_log_loss', 'mae_score', 'mae_team_a_games', 'mae_team_b_games', 'cold_class_log_loss', 'points_rho', 'points_rho_top',
                 'points_rho_min_sets')


def class_labels(a, b):
    """Class index for each set from team A and team B games; raises on a score outside SET_SCORES."""
    lookup = {(w, l): k for k, (w, l) in enumerate(SET_SCORES)}
    labels = []
    for x, y in zip(np.asarray(a, int), np.asarray(b, int)):
        key = (x, y) if x > y else (y, x)
        if key not in lookup:
            raise ValueError(f'Set score {x}-{y} is not one of {SET_SCORES}')
        labels.append(lookup[key] + (0 if x > y else N_SCORES))
    return np.array(labels, dtype=np.int64)


def class_targets(matches, groups):
    """score_targets plus the 14-class label and the Task 1 win label, in set order."""
    targets = score_targets(matches, groups)
    for t in targets.values():
        t['label'] = class_labels(t['a'], t['games'] - t['a'])
        t['win'] = (t['label'] < N_SCORES).astype(float)
    return targets


def rps(labels, probs):
    """Mean ranked probability score over sets, with classes in ORDINAL order (0 = perfect, 1 = worst)."""
    labels, probs = np.asarray(labels), np.asarray(probs, float)
    position = np.argsort(ORDINAL)[labels]
    cdf_pred = np.cumsum(probs[:, ORDINAL], axis=1)
    cdf_true = (np.arange(N_CLASSES)[None, :] >= position[:, None]).astype(float)
    return float((((cdf_pred - cdf_true)[:, :-1]) ** 2).sum(1).mean() / (N_CLASSES - 1))


def player_points(t, probs, n_players):
    """Per player index: sets, actual points, expected points and points from the most likely score."""
    probs = np.asarray(probs, float)
    top = probs.argmax(1)
    ids = t['teams'].ravel()  # slots team_a_1, team_a_2, team_b_1, team_b_2

    def total(a_side, b_side):
        return np.bincount(ids, np.column_stack([a_side, a_side, b_side, b_side]).ravel(), n_players)

    return pd.DataFrame({'sets': np.bincount(ids, minlength=n_players),
                         'actual_points': total(t['a'], t['games'] - t['a']),
                         'expected_points': total(probs @ A_GAMES, probs @ B_GAMES),
                         'top_score_points': total(A_GAMES[top], B_GAMES[top])})


def points_metrics(t, probs, n_players, min_sets=MIN_SETS):
    """Spearman rho between predicted and actual points, for all players in the split and for min_sets+."""
    table = player_points(t, probs, n_players)
    played, regular = table[table.sets > 0], table[table.sets >= min_sets]
    return {'players': int(len(played)), 'players_min_sets': int(len(regular)), 'min_sets': min_sets,
            'points_rho': _spearman(played.expected_points.to_numpy(), played.actual_points.to_numpy()),
            'points_rho_top': _spearman(played.top_score_points.to_numpy(), played.actual_points.to_numpy()),
            'points_rho_min_sets': _spearman(regular.expected_points.to_numpy(), regular.actual_points.to_numpy()),
            'attendance_rho': _spearman(played.sets.to_numpy().astype(float), played.actual_points.to_numpy()),
            'attendance_rho_min_sets': _spearman(regular.sets.to_numpy().astype(float),
                                                 regular.actual_points.to_numpy())}


def class_metrics(labels, probs):
    """Class log loss, ranked probability score, exact-score accuracy and within-one-game rate
    (right winner, each team's games off by at most 1) for true class labels and (sets, 14) probs."""
    labels, probs = np.asarray(labels), np.asarray(probs, float)
    if len(labels) == 0:
        return {'n': 0, 'class_log_loss': None, 'rps': None, 'class_accuracy': None, 'within_one': None}
    picked = np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1)
    top = probs.argmax(1)
    same_winner = (top < N_SCORES) == (labels < N_SCORES)
    close = np.maximum(np.abs(A_GAMES[top] - A_GAMES[labels]), np.abs(B_GAMES[top] - B_GAMES[labels])) <= 1
    return {'n': len(labels), 'class_log_loss': float(-np.log(picked).mean()), 'rps': rps(labels, probs),
            'class_accuracy': float((top == labels).mean()), 'within_one': float((same_winner & close).mean())}


def expected_share(probs):
    """Team A's expected share of games, sum_k P(k) * A games(k) / games(k)."""
    return np.asarray(probs, float) @ A_SHARE


def evaluate_class(t, probs, n_players):
    """Binomial Task 2 metrics on the expected share, plus class, win and expected-games metrics."""
    probs = np.asarray(probs, float)
    result = evaluate_score(t, expected_share(probs), n_players)
    cold = t['cold']
    result['class'] = class_metrics(t['label'], probs)
    result['class_cold_start'] = class_metrics(t['label'][cold], probs[cold])
    result['class_established'] = class_metrics(t['label'][~cold], probs[~cold])
    result['win'] = metrics(t['win'], probs[:, :N_SCORES].sum(1))
    result.update(games_errors(t, probs))
    result['points'] = points_metrics(t, probs, n_players)
    return result


def games_errors(t, probs):
    """Errors in expected games: team A, team B and the score error for both teams (their mean)."""
    probs = np.asarray(probs, float)
    a = np.abs(probs @ A_GAMES - t['a'])
    b = np.abs(probs @ B_GAMES - (t['games'] - t['a']))
    return {'mae_score': float(np.mean((a + b) / 2)), 'mae_team_a_games': float(np.mean(a)),
            'mae_team_b_games': float(np.mean(b))}


def flat_class(result):
    """The class-table metrics of one evaluate_class result."""
    return {'class_log_loss': result['class']['class_log_loss'], 'rps': result['class']['rps'],
            'class_accuracy': result['class']['class_accuracy'],
            'within_one': result['class']['within_one'], 'win_accuracy': result['win']['accuracy'],
            'win_roc_auc': result['win']['roc_auc'], 'win_log_loss': result['win']['log_loss'],
            'mae_score': result['mae_score'], 'mae_team_a_games': result['mae_team_a_games'],
            'mae_team_b_games': result['mae_team_b_games'],
            'cold_class_log_loss': result['class_cold_start']['class_log_loss'],
            'points_rho': result['points']['points_rho'], 'points_rho_top': result['points']['points_rho_top'],
            'points_rho_min_sets': result['points']['points_rho_min_sets']}


def summarize_class(results):
    """Mean and standard deviation over seeds; results: [flat_class dict]."""
    out = {}
    for k in CLASS_METRICS:
        values = [r[k] for r in results if r[k] is not None]
        out[k] = {'mean': float(np.mean(values)) if values else None, 'std': float(np.std(values)) if values else None}
    return out


def summaries(per_seed, splits):
    """(score-style summary for the Task 2 table, class summary) over seeds."""
    return ({s: summarize([flat(r[s]) for r in per_seed]) for s in splits},
            {s: summarize_class([flat_class(r[s]) for r in per_seed]) for s in splits})


def prediction_columns(name, probs):
    """CSV columns for one model: P(A wins), expected share, expected team A and B games, most likely
    score, and the 14 probabilities."""
    probs = np.asarray(probs, float)
    return {f'{name}_p_a_wins': probs[:, :N_SCORES].sum(1), f'{name}_share': expected_share(probs),
            f'{name}_a_games': probs @ A_GAMES, f'{name}_b_games': probs @ B_GAMES, f'{name}_top_class': [CLASS_NAMES[k] for k in probs.argmax(1)],
            **{f'{name}_p[{c}]': probs[:, k] for k, c in enumerate(CLASS_NAMES)}}


def class_table(summary):
    """Markdown table of the 14-class metrics (mean ± std over seeds) for the experiments log."""
    def cell(m):
        return '—' if m['mean'] is None else f"{m['mean']:.4f} ± {m['std']:.4f}"
    names = [('class_log_loss', 'Class log loss'), ('rps', 'RPS (secondary)'), ('class_accuracy', 'Exact score accuracy'),
             ('within_one', 'Within one game'), ('win_accuracy', 'Win accuracy'), ('win_roc_auc', 'Win ROC-AUC'),
             ('win_log_loss', 'Win log loss'), ('mae_score', 'Score error, both teams (games)'),
             ('mae_team_a_games', '|E[A games] − A games|'), ('mae_team_b_games', '|E[B games] − B games|'),
             ('points_rho', 'Points ρ, all players (expected points)'),
             ('points_rho_top', 'Points ρ, all players (most likely score)'),
             ('points_rho_min_sets', f'Points ρ, players with {MIN_SETS}+ sets (expected points)')]
    lines = ['| Metric | Train | Validation | Test |', '| --- | ---: | ---: | ---: |']
    lines += [f"| {label} | {cell(summary['train'][k])} | {cell(summary['validation'][k])} | {cell(summary['test'][k])} |"
              for k, label in names]
    return '\n'.join(lines)


def save_points(out, targets, probs, player_ids, model):
    """{split}_points.csv: each player's sets, actual points and predicted points from `model`'s probabilities."""
    for split, t in targets.items():
        table = player_points(t, probs[split][model], len(player_ids))
        table.insert(0, 'player_id', player_ids)
        table = table[table.sets > 0].sort_values('actual_points', ascending=False)
        table['actual_rank'] = table.actual_points.rank(ascending=False, method='min').astype(int)
        table['expected_rank'] = table.expected_points.rank(ascending=False, method='min').astype(int)
        table.to_csv(f'{out}/{split}_points.csv', index=False)


def points_note(result):
    """One sentence on the attendance-only reference for the points correlations."""
    p = result['points']
    def fmt(v):
        return '—' if v is None else f'{v:.4f}'
    return (f"Ranking players by sets played alone gives points ρ {fmt(p['attendance_rho'])} over all "
            f"{p['players']} players and {fmt(p['attendance_rho_min_sets'])} over the {p['players_min_sets']} "
            f"with {p['min_sets']}+ sets")


PLAYER_GRAPH_CLASS_LABELS = {'rgcn': 'Player-graph R-GCN', 'sage': 'Player-graph GraphSAGE'}


def run_graph_score_class(players, matches, audit, output, epochs=60, seeds=(42, 43, 44, 45, 46), decoder='sum',
                          log_path='reports/experiments.md', command=None):
    """Task 2 as 14 classes with the player-graph R-GCN and GraphSAGE (utcgnn/models.py, readout='class').

    Same graph, base features, decoders and online protocol as `train`; the readout gives the 14
    set-score logits, trained with cross-entropy (log loss), epoch chosen by validation class log loss.
    """
    import json
    from datetime import datetime
    from pathlib import Path
    import torch
    from .experiment import probabilities, split_sessions, train_graph
    from .score import report_base, save_score_outputs
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    splits, groups, _ = split_sessions(players, matches)
    targets = class_targets(matches, groups)
    n_players = len(players)
    by_id = matches.set_index('match_id')
    per_session = [torch.tensor(class_labels(by_id.loc[s.ids, 'team_a_score'], by_id.loc[s.ids, 'team_b_score']))
                   for s in groups['train']]
    score = {'kind': 'class', 'train': per_session, 'validation': targets['validation']['label']}
    probs = {s: {} for s in groups}
    results = {k: [] for k in PLAYER_GRAPH_CLASS_LABELS}
    selected = {k: {} for k in PLAYER_GRAPH_CLASS_LABELS}
    for seed in seeds:
        for kind in PLAYER_GRAPH_CLASS_LABELS:
            model, mean, scale, best_epoch, trace = train_graph(kind, groups['train'], groups['validation'],
                                                                epochs, seed, decoder, score)
            selected[kind][seed] = best_epoch
            for s, g in groups.items():
                probs[s][f'{kind}_seed{seed}'] = probabilities(model, g, mean, scale)
            results[kind].append({s: evaluate_class(targets[s], probs[s][f'{kind}_seed{seed}'], n_players)
                                  for s in groups})
            pd.DataFrame(trace).to_csv(out / f'{kind}_seed{seed}_training.csv', index=False)
            torch.save({'state_dict': model.state_dict(), 'mean': mean, 'scale': scale, 'kind': kind,
                        'decoder': decoder, 'task': 'score_class', 'readout': 'class',
                        'player_ids': players.player_id.tolist(),
                        'include_flagged': audit['policy'] == 'include_flagged',
                        'selection_end': str(max(x.session for x in groups['validation']).date())},
                       out / f'{kind}_seed{seed}.pt')
    columns = {s: {} for s in groups}
    for s in groups:
        for kind in PLAYER_GRAPH_CLASS_LABELS:
            names = [f'{kind}_seed{seed}' for seed in seeds]
            for name in names:  # per seed: P(A wins), share, expected A games and top class
                columns[s].update({k: v for k, v in prediction_columns(name, probs[s][name]).items() if '_p[' not in k})
            probs[s][f'{kind}_seed_mean'] = np.mean([probs[s][n] for n in names], axis=0)
            columns[s].update(prediction_columns(f'{kind}_seed_mean', probs[s][f'{kind}_seed_mean']))
    save_score_outputs(out, targets, columns, players.player_id.tolist(),
                       standings_model=[f'{k}_seed_mean_share' for k in PLAYER_GRAPH_CLASS_LABELS])
    for s in groups:
        path = out / f'{s}_predictions.csv'
        table = pd.read_csv(path)
        table.insert(6, 'score_class', [CLASS_NAMES[k] for k in targets[s]['label']])
        table.to_csv(path, index=False)
    for kind in PLAYER_GRAPH_CLASS_LABELS:
        save_points(out, targets, probs, players.player_id.tolist(), f'{kind}_seed_mean')
        for s in groups:  # one points file per model
            Path(out / f'{s}_points.csv').rename(out / f'{s}_points_{kind}.csv')
    suffix = '' if decoder == 'sum' else f' ({decoder} decoder)'
    models = {}
    for kind, runs in results.items():
        summary, class_summary = summaries(runs, list(groups))
        models[kind] = {'summary': summary, 'class_summary': class_summary,
                        'per_seed': {str(seed): {s: flat_class(r[s]) for s in groups} for seed, r in zip(seeds, runs)}}
    run_at = datetime.now().strftime('%Y-%m-%d %H:%M')
    report = {**report_base(splits, audit, targets, n_players), 'formulation': '14-class',
              'model': f'player_graph_score_class_{decoder}', 'run_at': run_at, 'decoder': decoder, 'epochs': epochs,
              'seeds': list(seeds), 'classes': CLASS_NAMES, 'selected_epochs': selected, 'models': models,
              'rows': {f'{PLAYER_GRAPH_CLASS_LABELS[k]}{suffix}, 14-class': v['summary'] for k, v in models.items()}}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if log_path:
        from .reporting import log_markdown
        body = f"""
### Task 2 (14 classes) player-graph GNNs, {decoder} decoder (`utcgnn/score_class.py`, `utcgnn/models.py`)

Last run: {run_at} · `{command or 'python -m utcgnn train --task score-class'}` · outputs in `{out}`

- **Model:** the Task 1 player graph (base features), R-GCN and GraphSAGE with the {decoder} decoder. The readout g gives the 7 A-wins logits from [z_A ; z_B] and the 7 B-wins logits from [z_B ; z_A], then a softmax over 14, so swapping the teams mirrors every class.
- **Training:** cross-entropy (class log loss), full batch, Adam (learning rate 0.005, weight decay 0.001), up to {epochs} epochs, epoch chosen by validation class log loss. Seeds {', '.join(map(str, seeds))}; selected epochs: {'; '.join(f"{PLAYER_GRAPH_CLASS_LABELS[k]} {', '.join(str(e) for e in v.values())}" for k, v in selected.items())}.

""" + '\n\n'.join(f"**{PLAYER_GRAPH_CLASS_LABELS[k]}{suffix}**, mean ± standard deviation over {len(seeds)} seeds:\n\n"
                   + class_table(v['class_summary']) for k, v in models.items())
        log_markdown(log_path, f'score_class_player_graph_{decoder}', body)
    return report
