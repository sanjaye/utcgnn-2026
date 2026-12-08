"""Task 3 (utcgnn/cold_start.py): experience counts, newcomer relabeling, rolling-fold season cuts,
the session-blocked bootstrap and the both-teams score error."""
import unittest

import numpy as np
import pandas as pd

from utcgnn.cold_start import blocked_bootstrap, experience, relabel, task1_path
from utcgnn.data import SLOTS, snapshots, through_season


def fixture():
    """Four seasons of one set per day; p5 joins in the third season."""
    players = pd.DataFrame({'player_id': ['p1', 'p2', 'p3', 'p4', 'p5'],
                            'pseudonym': ['one', 'two', 'three', 'four', 'five']})
    rows = []
    for i in range(8):
        day = pd.Timestamp(f'{2023 + i // 2}-01-{1 + i % 2:02d}')
        late = i >= 4
        rows.append({'match_id': f'm{i}', 'season': str(2023 + i // 2), 'session': day,
                     'timestamp': f'{day.date()}T00:00:00-08:00', 'court': 1, 'set_number': 1,
                     'team_a_1': 'p1', 'team_a_2': 'p5' if late else 'p2', 'team_b_1': 'p3', 'team_b_2': 'p4',
                     'team_a_win': i % 2, 'team_a_score': 6 if i % 2 else 2, 'team_b_score': 2 if i % 2 else 6})
    return players, pd.DataFrame(rows)


class ColdStartTests(unittest.TestCase):
    def test_experience_counts_earlier_sets_and_days(self):
        _, m = fixture()
        e = experience(m)
        self.assertTrue(e.loc['m0', 'no_history'])
        self.assertEqual(e.loc['m4', 'min_sets'], 0)  # p5's first set
        self.assertEqual(e.loc['m5', 'min_days'], 1)
        self.assertTrue(e.loc['m6', 'first_3_days'])  # p5's third day
        self.assertFalse(e.loc['m7', 'first_3_days'])

    def test_experience_matches_model_cold_flag(self):
        players, m = fixture()
        sessions, _ = snapshots(players, m)
        flags = np.concatenate([s.cold for s in sessions])
        np.testing.assert_array_equal(experience(m).loc[m.match_id, 'no_history'].to_numpy(), flags)

    def test_relabel_gives_fresh_history_only_in_that_season(self):
        players, m = fixture()
        p2, m2, alias = relabel(players, m, ['p1'], '2026')
        self.assertEqual(alias, {'p1': 'p1~new'})
        self.assertEqual(len(p2), 6)
        self.assertTrue((m2[m2.season == '2026'].team_a_1 == 'p1~new').all())
        self.assertTrue((m2[m2.season != '2026'].team_a_1 == 'p1').all())
        e = experience(m2, only={'p1~new'})
        self.assertTrue(e.loc['m6', 'no_history'])
        self.assertEqual(e.loc['m7', 'min_sets'], 1)
        self.assertTrue(np.isinf(e.loc['m0', 'min_sets']))  # sets without the alias never count

    def test_through_season_keeps_earlier_seasons(self):
        _, m = fixture()
        kept, audit = through_season(m, {'used_sets': len(m)}, '2025')
        self.assertEqual(sorted(kept.season.unique()), ['2023', '2024', '2025'])
        self.assertEqual(audit['used_sets'], 6)
        with self.assertRaises(ValueError):
            through_season(m, {}, '2024')

    def test_blocked_bootstrap_and_paths(self):
        b = blocked_bootstrap(np.full(6, -.1), np.repeat(['a', 'b', 'c'], 2), n=200)
        self.assertEqual(b['better_share'], 1.0)
        self.assertEqual(str(task1_path('train_sum_seed42')), 'artifacts/main')
        self.assertEqual(str(task1_path('train_concat_seed44')), 'artifacts/seed_check/concat_seed44')
        self.assertEqual(str(task1_path('hetero_gat_score')), 'artifacts/hetero_gat_score')

    def test_score_error_counts_both_teams(self):
        from utcgnn.cold_start import _column, per_set_loss, score
        from utcgnn.score_class import CLASS_NAMES
        frame = pd.DataFrame(0., index=range(2), columns=[f'm_p[{c}]' for c in CLASS_NAMES])
        frame['team_a_score'], frame['team_b_score'] = [6, 7], [4, 5]
        frame.loc[0, 'm_p[A 6-4]'] = 1                                  # exact: no error
        frame.loc[1, ['m_p[A 6-4]', 'm_p[B 7-5]']] = .5                 # E[A] = 5.5, E[B] = 5.5 for an actual 7-5
        p = _column(frame, 'm', 2)
        np.testing.assert_allclose(p[1], [5.5, .5, 5.5])
        t = {'a': np.array([6., 7.]), 'b': np.array([4., 5.]), 'won': np.array([1, 1])}
        np.testing.assert_allclose(per_set_loss(2, t, p), [0, (1.5 + .5) / 2])
        r = score(2, t, p)
        self.assertAlmostEqual(r['mae_score'], .5)
        self.assertAlmostEqual(r['mae_team_a_games'], .75)
        self.assertAlmostEqual(r['mae_team_b_games'], .25)  # team B's error differs from team A's


if __name__ == '__main__':
    unittest.main()
