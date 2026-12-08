"""Task 2 as 14 classes: multinomial logistic regression and XGBoost baselines.

Same target, splits, online protocol and metrics as the 14-class player–set GNNs
(utcgnn/score_class.py), and the same extra features (NTRP and 8 AM weather).

Per set, player features are the 5 pre-session history features plus usta_ntrp and
has_ntrp (0 when missing). Set-level features are week of season, court, and 8 AM
temperature, relative humidity and wind speed on the set's date: the GNN target features.

    XGBoost   per-team sum, min and max of the 7 player features (21 + 21), the team A − team B
              difference of the sums (7) and the 5 set-level features: 54 columns.
              multi:softprob, hyperparameters from the Task 1 search space by randomized search
              with GroupKFold by session date on the training seasons, scored by log loss.
    Logistic  multinomial on standardized team A − team B sums (7), team A + team B sums (7)
              and the set-level features (5); C chosen by the same grouped CV.

Both are trained on every training set twice, as listed and with the teams swapped (labels
mirrored: "A wins s" <-> "B wins s"), and predictions average the listed probabilities with
the mirrored probabilities of the swapped listing, so P(A wins s | A vs B) = P(B wins s | B vs A)
exactly.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  Loaded before xgboost so its bundled OpenMP runtime serves xgboost on macOS.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data import FEATURES
from .experiment import split_sessions
from .hetero_data import NTRP_FEATURES, WEATHER_FEATURES, WEATHER_VARIABLES
from .score import cell, flat, log_score, report_base, save_score_outputs, score_table
from .score_class import (CLASS_NAMES, MIRROR_CLASSES, N_CLASSES, N_SCORES, class_metrics, class_table, class_targets, evaluate_class,
                          flat_class, points_note, prediction_columns, save_points)
from .xgboost_baseline import SEARCH_SPACE

PLAYER_FEATURES = list(FEATURES) + NTRP_FEATURES
SET_FEATURES = ['week_of_season', 'court'] + WEATHER_FEATURES
AGGREGATES = ('sum', 'min', 'max')
XGB_FEATURES = ([f'team_a_{agg}_{f}' for agg in AGGREGATES for f in PLAYER_FEATURES]
                + [f'team_b_{agg}_{f}' for agg in AGGREGATES for f in PLAYER_FEATURES]
                + [f'diff_sum_{f}' for f in PLAYER_FEATURES] + SET_FEATURES)
LOGISTIC_FEATURES = ([f'diff_sum_{f}' for f in PLAYER_FEATURES] + [f'total_sum_{f}' for f in PLAYER_FEATURES]
                     + SET_FEATURES)
MIRROR = MIRROR_CLASSES  # class k listed one way is class MIRROR[k] the other way
LABELS = {'logistic': 'Logistic regression (multinomial) + NTRP + weather, 14-class',
          'xgboost': 'XGBoost + NTRP + weather, 14-class'}


def set_inputs(matches, groups, ntrp, weather):
    """Per split: (team A, team B) player-feature arrays (sets, 2, 7) and set-level features (sets, 5)."""
    by_id = matches.set_index('match_id')
    season_start = matches.groupby('season').session.min()
    out = {}
    for split, g in groups.items():
        players = np.concatenate([np.concatenate([s.x.numpy(), ntrp], 1)[s.teams.numpy()] for s in g])
        rows = by_id.loc[[i for s in g for i in s.ids]]
        session = pd.to_datetime(rows.session).dt.normalize()
        week = ((session - rows.season.map(season_start)).dt.days / 7).to_numpy(float)
        conditions = weather.reindex(session)[WEATHER_VARIABLES].to_numpy(float)
        if np.isnan(conditions).any():
            raise ValueError('Weather is missing for at least one match date')
        out[split] = (players[:, :2], players[:, 2:], np.column_stack([week, rows.court.to_numpy(float), conditions]))
    return out


def xgb_design(a, b, s):
    """XGBoost rows: sum, min and max of each team's player features, A − B sums, then set features s."""
    def summarize(team):
        return np.concatenate([team.sum(1), team.min(1), team.max(1)], axis=1)
    return np.concatenate([summarize(a), summarize(b), a.sum(1) - b.sum(1), s], axis=1)


def logistic_design(a, b, s):
    """Logistic-regression rows: A − B and A + B summed player features, then set features s."""
    return np.concatenate([a.sum(1) - b.sum(1), a.sum(1) + b.sum(1), s], axis=1)


def augmented(design, a, b, s, labels):
    """Training rows as listed and with the teams swapped (labels mirrored)."""
    return np.concatenate([design(a, b, s), design(b, a, s)]), np.concatenate([labels, MIRROR[labels]])


def symmetric_proba(model, design, a, b, s):
    """Average of the listed probabilities and the mirrored probabilities of the swapped listing."""
    return (model.predict_proba(design(a, b, s)) + model.predict_proba(design(b, a, s))[:, MIRROR]) / 2


def _number(v):
    """A JSON-friendly int or float."""
    return int(v) if isinstance(v, (int, np.integer)) else float(v)


def run_score_class_baselines(players, matches, audit, output, ntrp, weather, n_iter=60, cv_folds=3, seed=42,
                              log_path='reports/experiments.md', command=None):
    """The `score-class-baselines` command (Task 2, 14 classes): multinomial logistic regression and
    XGBoost multi:softprob on the same features, with swapped-team augmentation and symmetric
    prediction. XGBoost is tuned by randomized search with game-day-grouped CV. Writes metrics,
    predictions and standings to `output`."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    splits, groups, _ = split_sessions(players, matches)
    targets = class_targets(matches, groups)
    inputs = set_inputs(matches, groups, ntrp, weather)
    n_players = len(players)
    a, b, s = inputs['train']
    y = targets['train']['label']
    dates = np.array(targets['train']['session'])
    cv = GroupKFold(n_splits=cv_folds)

    x_log, y_log = augmented(logistic_design, a, b, s, y)
    logistic_search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {'logisticregression__C': [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
        scoring='neg_log_loss', cv=cv, n_jobs=-1, refit=True)
    logistic_search.fit(x_log, y_log, groups=np.concatenate([dates, dates]))

    x_xgb, y_xgb = augmented(xgb_design, a, b, s, y)
    xgb_search = RandomizedSearchCV(
        XGBClassifier(objective='multi:softprob', num_class=N_CLASSES, eval_metric='mlogloss', tree_method='hist',
                      n_jobs=1, random_state=seed),
        SEARCH_SPACE, n_iter=n_iter, scoring='neg_log_loss', cv=cv, n_jobs=-1, random_state=seed, refit=True)
    xgb_search.fit(x_xgb, y_xgb, groups=np.concatenate([dates, dates]))

    models = {'logistic': (logistic_search.best_estimator_, logistic_design),
              'xgboost': (xgb_search.best_estimator_, xgb_design)}
    probs = {split: {name: symmetric_proba(m, d, *inputs[split]) for name, (m, d) in models.items()} for split in groups}
    results = {name: {split: evaluate_class(targets[split], probs[split][name], n_players) for split in groups}
               for name in models}

    columns = {split: {} for split in groups}
    for split in groups:
        for name in models:
            columns[split].update(prediction_columns(name, probs[split][name]))
    save_score_outputs(out, targets, columns, players.player_id.tolist(),
                       standings_model=[f'{name}_share' for name in models])
    for split in groups:
        path = out / f'{split}_predictions.csv'
        table = pd.read_csv(path)
        table.insert(6, 'score_class', [CLASS_NAMES[k] for k in targets[split]['label']])
        table.to_csv(path, index=False)
    for name in models:  # {split}_points.csv per model, so the file names say which model they come from
        (out / name).mkdir(exist_ok=True)
        save_points(out / name, targets, probs, players.player_id.tolist(), name)
    importance = pd.DataFrame({'feature': XGB_FEATURES, 'gain': xgb_search.best_estimator_.feature_importances_})
    importance = importance.sort_values('gain', ascending=False)
    importance.to_csv(out / 'feature_importance.csv', index=False)
    xgb_params = {k: _number(v) for k, v in xgb_search.best_params_.items()}
    log_c = float(logistic_search.best_params_['logisticregression__C'])
    tuning = {'logistic': {'method': 'GridSearchCV over C, GroupKFold by session date', 'cv_folds': cv_folds,
                           'best_C': log_c, 'best_cv_log_loss': float(-logistic_search.best_score_)},
              'xgboost': {'method': 'RandomizedSearchCV, GroupKFold by session date', 'n_iter': n_iter,
                          'cv_folds': cv_folds, 'best_params': xgb_params,
                          'best_cv_log_loss': float(-xgb_search.best_score_),
                          'cv_log_loss_std': float(xgb_search.cv_results_['std_test_score'][xgb_search.best_index_])}}
    run_at = datetime.now().strftime('%Y-%m-%d %H:%M')
    # 'rows' feeds the Task 2 summary table (expected share); 'class_rows' the 14-class metrics.
    report = {**report_base(splits, audit, targets, n_players), 'formulation': '14-class',
              'model': 'score_class_baselines', 'run_at': run_at, 'seed': seed, 'classes': CLASS_NAMES,
              'features': {'xgboost': XGB_FEATURES, 'logistic': LOGISTIC_FEATURES}, 'tuning': tuning,
              'metrics': results,
              'rows': {LABELS[n]: {sp: flat(results[n][sp]) for sp in groups} for n in models},
              'class_rows': {LABELS[n]: {sp: flat_class(results[n][sp]) for sp in groups} for n in models}}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    if log_path:
        def single(name):  # class_table expects {'mean', 'std'} per metric; a single run has std 0
            return {sp: {k: {'mean': v, 'std': 0.0} for k, v in report['class_rows'][LABELS[name]][sp].items()}
                    for sp in groups}
        prior = np.bincount(y, minlength=N_CLASSES) / len(y)
        prior_ll = {sp: class_metrics(targets[sp]['label'], np.tile(prior, (len(targets[sp]['label']), 1)))
                    ['class_log_loss'] for sp in groups}
        params = ', '.join(f'`{k}={v:.4g}`' if isinstance(v, float) else f'`{k}={v}`' for k, v in xgb_params.items())
        top = ', '.join(f'`{f}`' for f in importance.feature.head(8))
        n_cold = results['xgboost']['validation']['class_cold_start']['n']
        body = f"""
### Task 2 (14 classes) baselines: multinomial logistic regression and XGBoost (`utcgnn/score_class_baselines.py`)

Last run: {run_at} · `{command or 'python -m utcgnn score-class-baselines'}` · outputs in `{out}`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6, as for the 14-class GNNs.
- **Features:** 7 per player (the 5 pre-session history features, `usta_ntrp`, `has_ntrp`) and 5 per set (week of season, court, 8 AM temperature, humidity and wind). XGBoost: per-team sum, min and max, the A − B difference of sums and the set features ({len(XGB_FEATURES)} columns). Logistic regression: standardized A − B sums, A + B sums and the set features ({len(LOGISTIC_FEATURES)} columns).
- **Symmetry:** trained on every set as listed and with the teams swapped (labels mirrored); predictions average both orientations, so swapping the teams mirrors every class exactly.
- **Tuning (training seasons only, {cv_folds}-fold CV grouped by session date, log loss):** logistic C = {log_c:g} (CV log loss {tuning['logistic']['best_cv_log_loss']:.4f}); XGBoost {n_iter} random candidates from the Task 1 search space, best CV log loss {tuning['xgboost']['best_cv_log_loss']:.4f} ± {tuning['xgboost']['cv_log_loss_std']:.4f}, selected {params}.
- **Top XGBoost features by gain:** {top}

Multinomial logistic regression (single run):

{class_table(single('logistic'))}

XGBoost (single run):

{class_table(single('xgboost'))}

The ± values are 0: these are single deterministic runs. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games; points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split). {points_note(results['xgboost']['test'])} (test); per-player tables in `{out}/<model>/test_points.csv`. Predicting the training-season class frequencies for every set gives class log loss {prior_ll['train']:.4f} (train), {prior_ll['validation']:.4f} (validation), {prior_ll['test']:.4f} (test). Validation cold-start class log loss (n={n_cold}): logistic {cell(results['logistic']['validation']['class_cold_start']['class_log_loss'])}, XGBoost {cell(results['xgboost']['validation']['class_cold_start']['class_log_loss'])}.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

{score_table(report['rows'])}
"""
        log_score(log_path, 'score_class_baselines', body, report)
    return report
