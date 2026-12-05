"""Tests for the PyG player–set graph and models. Skipped when torch_geometric is not installed."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from test_temporal import fixture
from utcgnn.experiment import split_sessions

HAS_PYG = importlib.util.find_spec('torch_geometric') is not None
if HAS_PYG:
    from torch_geometric.data import Batch

    from utcgnn.hetero_data import EDGE_TYPES, build_graphs
    from utcgnn.hetero_experiment import run_hetero
    from utcgnn.hetero_models import PlayerSetGNN


def graphs_for(players, matches):
    _, groups, _ = split_sessions(players, matches)
    graphs = build_graphs(players, matches, groups)
    return [g for split in ('train', 'validation', 'test') for g in graphs[split]]


def swap_sides(matches):
    """The same sets, listed with team A and team B exchanged."""
    m = matches.copy()
    m[['team_a_1', 'team_a_2', 'team_b_1', 'team_b_2']] = matches[['team_b_1', 'team_b_2', 'team_a_1', 'team_a_2']].to_numpy()
    m[['team_a_score', 'team_b_score']] = matches[['team_b_score', 'team_a_score']].to_numpy()
    m['team_a_win'] = 1 - matches.team_a_win
    return m


@unittest.skipUnless(HAS_PYG, 'torch_geometric not installed')
class HeteroGraphTests(unittest.TestCase):
    def test_graph_holds_only_earlier_sets_and_unlabeled_targets(self):
        p, m = fixture()
        m.loc[1, 'session'] = m.loc[0, 'session']  # two sets on the first date
        graphs = graphs_for(p, m)
        dates = sorted(m.session.unique())
        for g, date in zip(graphs, dates):
            earlier = int((m.session < date).sum())
            tonight = int((m.session == date).sum())
            self.assertEqual(g['past_set'].num_nodes, earlier)
            # Real and swapped copy of each target; 2 features, no score or result.
            self.assertEqual(tuple(g['target'].x.shape), (2 * tonight, 2))
            self.assertEqual(len(g.y), tonight)
            # Each past set: 2 winners and 2 losers, with reverse edges.
            for et in EDGE_TYPES[:4]:
                self.assertEqual(g[et].edge_index.size(1), 2 * earlier)
            # Each target copy receives exactly 2 side-A and 2 side-B edges.
            for et in EDGE_TYPES[4:]:
                self.assertEqual(g[et].edge_index.size(1), 4 * tonight)
        # Same-date sets never appear in each other's history.
        self.assertEqual(graphs[0]['past_set'].num_nodes, 0)
        self.assertEqual(len(graphs[0].y), 2)

    def test_future_results_do_not_change_past_graphs(self):
        p, m = fixture()
        before = graphs_for(p, m)
        m.loc[3:, 'team_a_win'] = 1 - m.loc[3:, 'team_a_win']
        m.loc[3:, ['team_a_score', 'team_b_score']] = m.loc[3:, ['team_b_score', 'team_a_score']].to_numpy()
        after = graphs_for(p, m)
        for g0, g1 in zip(before[:4], after[:4]):  # dates up to and including the 4th
            for t in ('player', 'past_set', 'target'):
                torch.testing.assert_close(g0[t].x, g1[t].x)
            for et in EDGE_TYPES:
                torch.testing.assert_close(g0[et].edge_index, g1[et].edge_index)
        # Past-set features are side-neutral (winner's and loser's games), so a flipped
        # result shows up in which players hold the won and lost edges.
        won = ('player', 'won_in', 'past_set')
        self.assertFalse(torch.equal(before[4][won].edge_index, after[4][won].edge_index))

    def test_swap_readout_symmetries(self):
        p, m = fixture()
        listed = Batch.from_data_list(graphs_for(p, m))
        swapped = Batch.from_data_list(graphs_for(p, swap_sides(m)))
        partners = m.copy()
        partners[['team_a_1', 'team_a_2']] = m[['team_a_2', 'team_a_1']].to_numpy()
        reordered = Batch.from_data_list(graphs_for(p, partners))
        for kind in ('rgcn', 'sage', 'gat'):
            torch.manual_seed(0)
            model = PlayerSetGNN(kind, hidden=8, layers=4, dropout=0.5)
            for mode in ('eval', 'train'):  # train mode: dropout masks are shared by both copies
                getattr(model, mode)()
                torch.manual_seed(1)
                a = model(listed)
                torch.manual_seed(1)
                b = model(swapped)
                # Listing the teams the other way round negates the logit: P(A) + P(B) = 1.
                torch.testing.assert_close(a, -b)
            model.eval()
            torch.testing.assert_close(model(listed), model(reordered))  # partner order is irrelevant

    def test_gat_keeps_cold_start_player_features(self):
        # GATv2Conv uses only neighbors; the self term must carry a player with no edges.
        p, m = fixture()
        g = graphs_for(p, m)[0]  # first date: no past sets, so no incoming player edges
        self.assertEqual(g['past_set'].num_nodes, 0)
        torch.manual_seed(0)
        model = PlayerSetGNN('gat', hidden=8, layers=2, dropout=0.0).eval()
        players = model.encode(Batch.from_data_list([g]))['player']
        self.assertTrue((players.abs().sum(1) > 0).all())
        other = g.clone()
        other['player'].x = other['player'].x + 1
        self.assertFalse(torch.allclose(players, model.encode(Batch.from_data_list([other]))['player']))

    def test_run_writes_metrics_and_predictions(self):
        p, m = fixture()
        audit = {'policy': 'exclude_all_flagged', 'used_sets': len(m)}
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ('rgcn', 'sage', 'gat'):
                report = run_hetero(p, m, audit, tmp, kind, seeds=(1, 2), epochs=3, hidden=8, layers=2,
                                    device='cpu', log_path=Path(tmp) / 'log.md', reference_path=Path(tmp) / 'none.json')
                self.assertEqual(report['summary']['test']['log_loss']['mean'] is not None, True)
                preds = pd.read_csv(Path(tmp) / 'test_predictions.csv')
                self.assertTrue(preds[f'{kind}_seed_mean'].between(0, 1).all())
                self.assertTrue((Path(tmp) / f'{kind}_seed2.pt').exists())
                json.loads((Path(tmp) / 'metrics.json').read_text())
            self.assertIn('results:hetero_rgcn:start', (Path(tmp) / 'log.md').read_text())
            self.assertIn('results:hetero_sage:start', (Path(tmp) / 'log.md').read_text())


def write_extras(tmp, matches):
    """A ratings sheet laid out like data/player_usta_ratings.xlsx, and hourly weather files."""
    sheet = pd.DataFrame([['Player USTA ratings', None, None], [None, None, None],
                          ['Player ID', 'Original name', 'USTA NTRP'],
                          ['p1', 'A', 3.5], ['p2', 'B', None], ['p3', 'C', 4.0]])  # p4, p5 absent
    sheet.to_excel(Path(tmp) / 'ratings.xlsx', header=False, index=False)
    directory = Path(tmp) / 'weather'
    directory.mkdir()
    for k, day in enumerate(sorted(matches.session.unique())):
        day = pd.Timestamp(day)
        hours = pd.date_range(day, periods=24, freq='h')
        pd.DataFrame({'date': day.date(), 'time': hours, 'temperature_2m': np.arange(24) + 10 * k,
                      'relative_humidity_2m': 50.0 + k, 'wind_speed_10m': 2.0 + k}).to_csv(
            directory / f'la_weather_{day:%Y-%m-%d}.csv', index=False)
    return Path(tmp) / 'ratings.xlsx', directory


@unittest.skipUnless(HAS_PYG, 'torch_geometric not installed')
class ExtraFeatureTests(unittest.TestCase):
    def test_loaders(self):
        from utcgnn.hetero_data import load_ntrp, load_weather
        p, m = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            ratings, weather_dir = write_extras(tmp, m)
            ntrp = load_ntrp(ratings, p.player_id.tolist())
            # Missing rating (p2) and players absent from the sheet (p4, p5) get 0 and has_ntrp 0.
            np.testing.assert_array_equal(ntrp, [[3.5, 1], [0, 0], [4.0, 1], [0, 0], [0, 0]])
            weather = load_weather(weather_dir, m.session)
            self.assertEqual(len(weather), m.session.nunique())
            first = weather.iloc[0]
            self.assertEqual(first.temperature_2m, 8)  # the 8 AM row, not a daily aggregate
            self.assertEqual(first.relative_humidity_2m, 50)
            with self.assertRaises(FileNotFoundError):
                load_weather(weather_dir, [pd.Timestamp('2030-01-01')])

    def test_graph_features_and_swap_symmetry(self):
        from utcgnn.hetero_data import load_ntrp, load_weather, node_features
        p, m = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            ratings, weather_dir = write_extras(tmp, m)
            ntrp, weather = load_ntrp(ratings, p.player_id.tolist()), load_weather(weather_dir, m.session)

        def graphs(matches):
            _, groups, _ = split_sessions(p, matches)
            built = build_graphs(p, matches, groups, ntrp, weather)
            return [g for split in ('train', 'validation', 'test') for g in built[split]]

        listed = graphs(m)
        features = node_features(ntrp=True, weather=True)
        for t in ('player', 'past_set', 'target'):
            self.assertEqual(listed[-1][t].x.size(1), len(features[t]))
        # Player columns end with [usta_ntrp, has_ntrp]; target columns end with tonight's weather.
        torch.testing.assert_close(listed[0]['player'].x[:, -2:], torch.tensor(ntrp))
        day = sorted(m.session.unique())[-1]
        torch.testing.assert_close(listed[-1]['target'].x[0, -3:],
                                   torch.tensor(weather.loc[pd.Timestamp(day)].to_numpy(), dtype=torch.float32))
        # A past set carries the weather of its own date.
        torch.testing.assert_close(listed[-1]['past_set'].x[0, -3:],
                                   torch.tensor(weather.iloc[0].to_numpy(), dtype=torch.float32))
        swapped = Batch.from_data_list(graphs(swap_sides(m)))
        sizes = {t: len(f) for t, f in features.items()}
        for kind in ('rgcn', 'sage', 'gat'):
            torch.manual_seed(0)
            model = PlayerSetGNN(kind, hidden=8, layers=2, dropout=0.0, feature_sizes=sizes).eval()
            torch.testing.assert_close(model(Batch.from_data_list(listed)), -model(swapped))

    def test_run_with_extras_logs_its_own_section(self):
        p, m = fixture()
        audit = {'policy': 'exclude_all_flagged', 'used_sets': len(m)}
        from utcgnn.hetero_data import load_ntrp, load_weather
        with tempfile.TemporaryDirectory() as tmp:
            ratings, weather_dir = write_extras(tmp, m)
            report = run_hetero(p, m, audit, tmp, 'gat', seeds=(1,), epochs=2, hidden=8, layers=2, device='cpu',
                                log_path=Path(tmp) / 'log.md', reference_path=Path(tmp) / 'none.json',
                                ntrp=load_ntrp(ratings, p.player_id.tolist()),
                                weather=load_weather(weather_dir, m.session))
            self.assertEqual(report['model'], 'hetero_gat_ntrp_weather')
            self.assertIn('has_ntrp', report['node_features']['player'])
            log = (Path(tmp) / 'log.md').read_text()
            self.assertIn('results:hetero_gat_ntrp_weather:start', log)
            self.assertNotIn('results:hetero_gat:start', log)



@unittest.skipUnless(HAS_PYG, 'torch_geometric not installed')
class ScoreClassTests(unittest.TestCase):
    def test_labels_and_metrics(self):
        from utcgnn.score_class import CLASS_NAMES, class_labels, class_metrics
        labels = class_labels([6, 2, 7, 6], [3, 6, 6, 4])
        self.assertEqual([CLASS_NAMES[k] for k in labels], ['A 6-3', 'B 6-2', 'A 7-6', 'A 6-4'])
        with self.assertRaises(ValueError):
            class_labels([6], [5])  # 6-5 is not a possible set score
        probs = np.zeros((4, 14))
        probs[[0, 1, 2, 3], [3, 9, 3, 4]] = 1  # exact, exact, wrong (6-3 for 7-6), exact
        r = class_metrics(labels, probs)
        self.assertAlmostEqual(r['class_accuracy'], 0.75)
        self.assertAlmostEqual(r['within_one'], 0.75)
        probs[0] = 0
        probs[0, 4] = 1  # 6-4 for an actual 6-3: within one game
        self.assertAlmostEqual(class_metrics(labels, probs)['within_one'], 0.75)

    def test_games_errors_for_both_teams(self):
        from utcgnn.score_class import CLASS_NAMES, games_errors
        probs = np.zeros((2, 14))
        probs[0, CLASS_NAMES.index('A 6-3')] = 1        # actual A 6-3: exact
        probs[1, CLASS_NAMES.index('B 6-2')] = 1        # actual A 7-6: A off by 5, B off by 0
        e = games_errors({'a': np.array([6., 7.]), 'games': np.array([9., 13.])}, probs)
        self.assertAlmostEqual(e['mae_team_a_games'], 2.5)
        self.assertAlmostEqual(e['mae_team_b_games'], 0)
        self.assertAlmostEqual(e['mae_score'], 1.25)

    def test_rps_orders_classes_by_team_a_share(self):
        from utcgnn.score_class import CLASS_NAMES, MIRROR_CLASSES, class_labels, rps
        idx = {c: k for k, c in enumerate(CLASS_NAMES)}
        y = class_labels([6], [0])  # A 6-0, team A's best result
        onehot = lambda c: np.eye(14)[[idx[c]]]  # noqa: E731
        self.assertAlmostEqual(rps(y, onehot('A 6-0')), 0)
        self.assertAlmostEqual(rps(y, onehot('A 6-1')), 1 / 13)  # neighbouring score
        self.assertAlmostEqual(rps(y, onehot('B 6-0')), 1)  # opposite extreme
        self.assertAlmostEqual(rps(class_labels([7], [6]), onehot('B 7-6')), 1 / 13)  # A 7-6 next to B 7-6
        self.assertLess(rps(y, onehot('A 6-4')), rps(y, onehot('B 6-4')))
        # Listing the teams the other way round leaves the RPS unchanged.
        rng = np.random.default_rng(0)
        probs = rng.dirichlet(np.ones(14), 20)
        labels = rng.integers(0, 14, 20)
        self.assertAlmostEqual(rps(labels, probs), rps(MIRROR_CLASSES[labels], probs[:, MIRROR_CLASSES]))

    def test_player_points(self):
        from utcgnn.score_class import class_labels, player_points, points_metrics
        a, b = np.array([6., 3., 7.]), np.array([2., 6., 5.])
        t = {'a': a, 'games': a + b, 'label': class_labels(a, b),
             'teams': np.array([[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]])}
        exact = np.eye(14)[t['label']]
        table = player_points(t, exact, 5)
        # Player 0 is on team A in every set: 6 + 3 + 7 points; player 3 is always on team B.
        self.assertEqual(table.actual_points[0], 16)
        self.assertEqual(table.actual_points[3], 2 + 6 + 7)
        np.testing.assert_allclose(table.expected_points, table.actual_points)
        np.testing.assert_allclose(table.top_score_points, table.actual_points)
        self.assertEqual(table.sets[4], 0)
        r = points_metrics(t, exact, 5, min_sets=1)
        self.assertEqual(r['players'], 4)
        self.assertAlmostEqual(r['points_rho'], 1)

    def test_swapping_teams_mirrors_every_class(self):
        p, m = fixture()
        listed = Batch.from_data_list(graphs_for(p, m))
        swapped = Batch.from_data_list(graphs_for(p, swap_sides(m)))
        partners = m.copy()
        partners[['team_a_1', 'team_a_2']] = m[['team_a_2', 'team_a_1']].to_numpy()
        reordered = Batch.from_data_list(graphs_for(p, partners))
        for kind in ('rgcn', 'sage', 'gat'):
            torch.manual_seed(0)
            model = PlayerSetGNN(kind, hidden=8, layers=4, dropout=0.5, readout='class')
            for mode in ('eval', 'train'):
                getattr(model, mode)()
                torch.manual_seed(1)
                a = model(listed)
                torch.manual_seed(1)
                b = model(swapped)
                self.assertEqual(tuple(a.shape), (len(m), 14))
                # "A wins s" listed one way is "B wins s" listed the other way.
                torch.testing.assert_close(a, torch.cat([b[:, 7:], b[:, :7]], 1))
            model.eval()
            torch.testing.assert_close(model(listed), model(reordered))

    def test_run_writes_class_outputs(self):
        p, m = fixture()
        audit = {'policy': 'exclude_all_flagged', 'used_sets': len(m)}
        with tempfile.TemporaryDirectory() as tmp:
            report = run_hetero(p, m, audit, tmp, 'sage', seeds=(1, 2), epochs=3, hidden=8, layers=2, device='cpu',
                                log_path=Path(tmp) / 'log.md', task='score_class')
            self.assertEqual(report['task'], 'score')
            self.assertEqual(report['formulation'], '14-class')
            self.assertIsNotNone(report['class_summary']['test']['class_log_loss']['mean'])
            preds = pd.read_csv(Path(tmp) / 'test_predictions.csv')
            probs = preds[[c for c in preds.columns if c.startswith('sage_seed_mean_p[')]]
            self.assertEqual(probs.shape[1], 14)
            np.testing.assert_allclose(probs.sum(1), 1, rtol=1e-5)
            self.assertTrue(preds.sage_seed1_share.between(0, 1).all())
            self.assertIn('sage_seed1_b_games', preds.columns)
            self.assertIsNotNone(report['class_summary']['test']['mae_score']['mean'])
            self.assertIn('score_class', preds.columns)
            self.assertTrue((Path(tmp) / 'test_standings.csv').exists())
            log = (Path(tmp) / 'log.md').read_text()
            self.assertIn('results:score_class_hetero_sage:start', log)



def class_fixture(seed=0):
    """Three seasons of dates (8 + 3 + 3) with 14 sets each, covering every score class."""
    from utcgnn.score_class import SET_SCORES
    rng = np.random.default_rng(seed)
    players = pd.DataFrame({'player_id': [f'p{i}' for i in range(8)], 'pseudonym': [f'n{i}' for i in range(8)]})
    rows, k = [], 0
    for season, (year, n_dates) in enumerate([(2023, 8), (2024, 3), (2025, 3)]):
        for d in range(n_dates):
            day = pd.Timestamp(f'{year}-02-01') + pd.Timedelta(weeks=d)
            for c in range(14):
                four = rng.choice(8, 4, replace=False)
                w, l = SET_SCORES[c % 7]
                a_wins = c < 7
                rows.append({'match_id': f'm{k}', 'season': str(year), 'session': day, 'court': 1 + c % 4,
                             'set_number': 1, **{slot: f'p{i}' for slot, i in zip(
                                 ['team_a_1', 'team_a_2', 'team_b_1', 'team_b_2'], four)},
                             'team_a_win': int(a_wins), 'team_a_score': w if a_wins else l,
                             'team_b_score': l if a_wins else w, 'validation_flags': ''})
                k += 1
    return players, pd.DataFrame(rows)


@unittest.skipUnless(HAS_PYG, 'torch_geometric not installed')
class ScoreClassBaselineTests(unittest.TestCase):
    def test_baselines_are_symmetric_and_logged(self):
        from utcgnn.hetero_data import load_ntrp, load_weather
        from sklearn.linear_model import LogisticRegression

        from utcgnn.score_class_baselines import (MIRROR, logistic_design, run_score_class_baselines, set_inputs,
                                                  symmetric_proba)
        p, m = class_fixture()
        audit = {'policy': 'exclude_all_flagged', 'used_sets': len(m)}
        with tempfile.TemporaryDirectory() as tmp:
            ratings, weather_dir = write_extras(tmp, m)
            ntrp, weather = load_ntrp(ratings, p.player_id.tolist()), load_weather(weather_dir, m.session)
            report = run_score_class_baselines(p, m, audit, Path(tmp) / 'out', ntrp, weather, n_iter=2, cv_folds=2,
                                               log_path=Path(tmp) / 'log.md')
            preds = pd.read_csv(Path(tmp) / 'out' / 'test_predictions.csv')
            for name in ('logistic', 'xgboost'):
                probs = preds[[c for c in preds.columns if c.startswith(f'{name}_p[')]]
                self.assertEqual(probs.shape[1], 14)
                np.testing.assert_allclose(probs.sum(1), 1, rtol=1e-5)
            self.assertEqual(report['task'], 'score')
            self.assertEqual(len(report['rows']), 2)
            self.assertEqual(set(report['tuning']), {'logistic', 'xgboost'})
            log = (Path(tmp) / 'log.md').read_text()
            self.assertIn('results:score_class_baselines:start', log)
            # symmetric_proba: swapping the teams mirrors every class, for any fitted model.
            _, groups, _ = split_sessions(p, m)
            a, b, s = set_inputs(m, groups, ntrp, weather)['test']
            fitted = LogisticRegression(max_iter=1000).fit(
                np.concatenate([logistic_design(a, b, s), logistic_design(b, a, s)]),
                np.concatenate([np.arange(len(a)) % 14, MIRROR[np.arange(len(a)) % 14]]))
            listed = symmetric_proba(fitted, logistic_design, a, b, s)
            swapped = symmetric_proba(fitted, logistic_design, b, a, s)
            np.testing.assert_allclose(listed, swapped[:, MIRROR], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
