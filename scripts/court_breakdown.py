"""Model performance by court group: top (courts 1-2), middle (3-5) and bottom (6-8).

Task 1: log loss, accuracy, ROC-AUC. Task 2: score error for both teams (14-class models).
Task 1/2 use the saved test-season predictions (405 sets, courts 1-8). Task 3 uses the cold-start
first-3-game-days sets of A (rolling folds; sets on courts 9-11, which exist only in earlier seasons,
are left out) and B (simulated newcomers, history erased). Scoring and the session-blocked bootstrap
are utcgnn.cold_start's, so the numbers match the other reports. No model is retrained.

    PYTHONPATH=. .venv/bin/python scripts/court_breakdown.py   # artifacts/court_breakdown.json, reports/court_breakdown.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utcgnn.cold_start import (ROLLING_FOLDS, TASK1_MODELS, TASK2_MODELS, _primary, evaluate_tables, experience,
                               relabel, task1_path)
from utcgnn.data import load_data, season_splits

COURTS = {'top': (1, 2), 'middle': (3, 4, 5), 'bottom': (6, 7, 8)}
LABELS = {'top': 'Top (courts 1–2)', 'middle': 'Middle (courts 3–5)', 'bottom': 'Bottom (courts 6–8)'}
OUT_JSON, OUT_MD = Path('artifacts/court_breakdown.json'), Path('reports/court_breakdown.md')


def court_groups(ids, court, extra=None):
    c = court.loc[ids].to_numpy()
    return {g: np.isin(c, cs) & (True if extra is None else extra) for g, cs in COURTS.items()}


def strip(rows):
    """JSON-safe: model, architecture, details and the per-group metrics and bootstrap."""
    return {k: {kk: vv for kk, vv in r.items()} for k, r in rows.items()}


def main_season(court):
    out = {}
    for task, models in ((1, TASK1_MODELS), (2, TASK2_MODELS)):
        keys = sorted({k for *_, src in models for k, _ in src})
        frames = {k: pd.read_csv(task1_path(k) / 'test_predictions.csv') for k in keys}
        ids = frames[keys[0]].match_id
        assert all(f.match_id.equals(ids) for f in frames.values())
        out[str(task)] = strip(evaluate_tables(task, models, frames, court_groups(ids, court),
                                               frames[keys[0]].session.astype(str).to_numpy()))
    return out


def rolling_first3(matches, court, root=Path('artifacts/task3/rolling')):
    exp = experience(matches)
    out = {}
    for task, models in ((1, TASK1_MODELS), (2, TASK2_MODELS)):
        keys = sorted({k for *_, src in models for k, _ in src})
        frames = {k: pd.concat([pd.read_csv(root / f / k / 'test_predictions.csv') for f in ROLLING_FOLDS],
                               ignore_index=True) for k in keys}
        ids = frames[keys[0]].match_id
        assert all(f.match_id.equals(ids) for f in frames.values())
        e = exp.loc[ids]
        out[str(task)] = strip(evaluate_tables(task, models, frames, court_groups(ids, court, e.first_3_days.to_numpy()),
                                               e.session.astype(str).to_numpy()))
    return out


def simulated_first3(players, matches, court, root=Path('artifacts/task3/simulated')):
    season = season_splits(matches)[-1]
    plan = [(d, json.loads((root / f'draw_{d}' / 'chosen.json').read_text())['chosen']) for d in range(5)]
    out = {}
    for task, models in ((1, TASK1_MODELS), (2, TASK2_MODELS)):
        keys = sorted({k for *_, src in models for k, _ in src})
        frames, masks, sessions = {k: [] for k in keys}, [], []
        for d, chosen in plan:
            _, m2, alias = relabel(players, matches, chosen, season)
            e = experience(m2, only=set(alias.values()))
            for k in keys:
                frames[k].append(pd.read_csv(root / f'draw_{d}' / k / 'test_predictions.csv'))
            ids = frames[keys[0]][-1].match_id
            masks.append(e.loc[ids].first_3_days.to_numpy())
            sessions.append((f'{d}:' + e.loc[ids].session.astype(str)).to_numpy())
        frames = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
        ids = frames[keys[0]].match_id
        out[str(task)] = strip(evaluate_tables(task, models, frames, court_groups(ids, court, np.concatenate(masks)),
                                               np.concatenate(sessions)))
    return out


def table(rows, task):
    p = _primary(task)
    unit = 'log loss' if task == 1 else 'score error, both teams'
    head = ['Model', 'Graph', 'Features'] + [f'{LABELS[g]}: {unit}' for g in COURTS]
    if task == 1:
        head += [f'{LABELS[g]}: accuracy / AUC' for g in COURTS]
    n = next(iter(rows.values()))
    lines = [', '.join(f"{LABELS[g]} n = {n[g]['n']}" for g in COURTS) + '.', '',
             '| ' + ' | '.join(head) + ' |', '| ' + ' | '.join(['---'] * 3 + ['---:'] * (len(head) - 3)) + ' |']
    for r in rows.values():
        graph = r['architecture'].replace('GNN: ', '')
        feats = r['details'][-1]
        cells = [r['model'], graph, feats]
        for g in COURTS:
            v = r[g][p]['mean']
            b = r['vs_best'][g]
            t = f'{v:.3f}'
            cells.append(f'**{t}**' if r['is_best'][g] else f"{t} ({b['better_share']:.0%})")
        if task == 1:
            cells += [f"{r[g]['accuracy']['mean']:.3f} / {r[g]['roc_auc']['mean']:.3f}" for g in COURTS]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main():
    players, matches, _ = load_data('data/morphed_players.xlsx', 'data/morphed_matches.csv')
    court = matches.set_index('match_id').court
    result = {'main': main_season(court), 'rolling_first_3_days': rolling_first3(matches, court),
              'simulated_first_3_days': simulated_first3(players, matches, court)}
    OUT_JSON.write_text(json.dumps(result, indent=1, allow_nan=False, default=float) + '\n')
    parts = ['# Model performance by court group\n',
             'Generated by `scripts/court_breakdown.py`. Top = courts 1–2, middle = 3–5, bottom = 6–8. '
             'Bold: best in the group; in brackets, the share of session-blocked bootstrap resamples in which '
             'the bold model beats that row. GNN rows are 5-seed means. Task 1: log loss (lower is better). '
             'Task 2: score error for both teams, in games per team (lower is better).\n']
    for key, title in (('main', 'Test season 2026 Jul–Dec (Tasks 1 and 2)'),
                       ('rolling_first_3_days', 'Task 3 A: real newcomers, first 3 game days (courts 1–8)'),
                       ('simulated_first_3_days', 'Task 3 B: simulated newcomers, first 3 game days')):
        for task in ('1', '2'):
            parts.append(f"## {title}: Task {task}\n\n{table(result[key][task], int(task))}\n")
    OUT_MD.write_text('\n'.join(parts))
    print('Wrote', OUT_JSON, OUT_MD)


if __name__ == '__main__':
    main()
