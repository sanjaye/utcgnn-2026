"""Ranking evaluation (utcgnn/ranking.py): points definitions, expected points, frozen (held-out)
players in both graphs, and that ghosts exist only before the test season."""
import importlib.util
import unittest

import numpy as np
import pandas as pd
import torch

from test_cold_start import fixture
from utcgnn.data import History, snapshots
from utcgnn.ranking import ghost, player_points, predicted_points

HAS_PYG = importlib.util.find_spec('torch_geometric') is not None


class RankingTests(unittest.TestCase):
    def test_points_are_games_won_by_each_side(self):
        _, m = fixture()
        pts = player_points(m.iloc[:2])
        # m0: A (p1, p2) lose 2-6; m1: A win 6-2.
        self.assertEqual(pts.loc['p1', 'points'], 8)
        self.assertEqual(pts.loc['p3', 'points'], 8)
        self.assertEqual(pts.loc['p1', 'games_played'], 16)
        share = pd.Series([.25, .75], index=['m0', 'm1'])
        pred = predicted_points(m.iloc[:2], share)
        self.assertAlmostEqual(pred['p1'], .25 * 8 + .75 * 8)
        self.assertAlmostEqual(pred['p3'], .75 * 8 + .25 * 8)

    def test_expected_points_need_no_set_length(self):
        from utcgnn.ranking import expected_points
        from utcgnn.score_class import CLASS_NAMES
        _, m = fixture()
        probs = pd.DataFrame(0., index=['m0'], columns=[f'p[{c}]' for c in CLASS_NAMES])
        probs.loc['m0', 'p[A 6-4]'] = .5
        probs.loc['m0', 'p[B 7-5]'] = .5
        pts = expected_points(m.iloc[:1], probs)
        self.assertAlmostEqual(pts['p1'], .5 * 6 + .5 * 5)  # team A: 6 or 5 games
        self.assertAlmostEqual(pts['p3'], .5 * 4 + .5 * 7)  # team B: 4 or 7 games

    def test_player_graph_class_holdout_runs(self):
        import tempfile
        from pathlib import Path
        from utcgnn.ranking import MODELS, train_heldout
        players, m = fixture()
        p2, m2, ghosts = ghost(players, m, ['p2'])  # p2 plays only in the training seasons
        with tempfile.TemporaryDirectory() as tmp:
            info = train_heldout(MODELS['pg_rgcn_sum'], p2, m2, ghosts, Path(tmp), seeds=(1,))
            self.assertEqual(info['masked_sets'], {'train': 4, 'validation': 0})
            preds = pd.read_csv(Path(tmp) / 'test_predictions.csv')
            np.testing.assert_allclose(preds.filter(like='p[').sum(axis=1), 1, atol=1e-5)

    def test_frozen_player_never_accumulates_but_partners_do(self):
        players, m = fixture()
        plain, _ = snapshots(players, m)
        frozen, history = snapshots(players, m, frozen=['p2'])
        i, j = history.lookup['p2'], history.lookup['p1']
        self.assertEqual(history.sets[i], 0)
        self.assertEqual(history.elo[i], 1500)
        self.assertEqual(history.counts[:, i].sum() + history.counts[:, :, i].sum(), 0)
        self.assertGreater(history.sets[j], 0)  # p1 still learns from sets with p2
        torch.testing.assert_close(frozen[3].x[i], plain[0].x[i])  # p2 always looks new

    def test_ghost_only_before_test_season(self):
        players, m = fixture()
        p2, m2, ghosts = ghost(players, m, ['p1'])
        self.assertEqual(ghosts, ['p1~ghost'])
        self.assertTrue((m2[m2.season == '2026'].team_a_1 == 'p1').all())
        self.assertTrue((m2[m2.season != '2026'].team_a_1 == 'p1~ghost').all())
        self.assertEqual(len(p2), len(players) + 1)

    @unittest.skipUnless(HAS_PYG, 'torch_geometric not installed')
    def test_frozen_players_have_no_past_set_edges(self):
        from utcgnn.experiment import split_sessions
        from utcgnn.hetero_data import build_graphs
        players, m = fixture()
        _, groups, _ = split_sessions(players, m, frozen=['p2'])
        g = build_graphs(players, m, groups, frozen=['p2'])['test'][-1]
        i = players.player_id.tolist().index('p2')
        for rel in ('won_in', 'lost_in'):
            self.assertFalse((g['player', rel, 'past_set'].edge_index[0] == i).any())
        self.assertGreater(g['player', 'won_in', 'past_set'].edge_index.size(1), 0)


if __name__ == '__main__':
    unittest.main()
