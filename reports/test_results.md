# UTC GNN automated test report

The full test suite passed on December 5, 2026. Python's `unittest` runner completed **61 tests in 4 seconds**, with **0 failures, 0 errors, and 0 skips** (Python 3.12.13, macOS).

| Area | File | Passed | Coverage |
| --- | --- | ---: | --- |
| Task 3 cold start | `tests/test_cold_start.py` | 6/6 | Earlier-set and game-day counts, agreement with the models' cold-start flag, simulated-newcomer relabeling, season cutoff for rolling folds, blocked bootstrap, Task 2 score error for both teams |
| Player–set graph models | `tests/test_hetero.py` | 15/15 | Only earlier sets in each graph, no future leakage, swap symmetry, cold-start player features, NTRP/weather loaders, 14-class labels, metrics (including team A and B games errors) and outputs |
| Partner lift | `tests/test_partner_lift.py` | 5/5 | Elo calibration, historical eligibility, partnership symmetry, posterior estimates, and report generation |
| Task 2 game share | `tests/test_score.py` | 7/7 | Targets in set order, MAE in games, team symmetry, standings, baseline, player-graph and player–set runs |
| Score prediction | `tests/test_score_prediction.py` | 5/5 | Legal scorelines, team symmetry, winner consistency, and player totals |
| Temporal logic and model behavior | `tests/test_temporal.py` | 12/12 | Leakage prevention, same-day batching, data loading, graph export, decoders, XGBoost symmetry, matchday inference, results log, and training artifacts |
| Ranking evaluation | `tests/test_ranking.py` | 6/6 | Points per set, expected points from 14-class probabilities, frozen history for held-out players, ghost IDs only before the test season, no past-set edges for frozen players, a 14-class hold-out run |
| Workbook processing | `tests/test_workbook.py` | 5/5 | Lineup parsing, actual-results matching, and validation of scores, totals, and pairings |

## Reproduce the run

From the repository root, using the project's Python 3.12 environment:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

On Windows (PowerShell): `.\.venv312\Scripts\python.exe -m unittest discover -s tests -v`.

This report covers the automated suite only. For model results, see [Tasks 1 and 2](model_comparison.md), [Task 3](task3_cold_start.md) and [the October 30 evaluation](oct30_results.md).

The previous report (November 24, 2026) covered 24 tests. Since then, tests were added for the player–set graph models, Task 2, the decoders and XGBoost, and Task 3.

## Individual results

Every test listed below passed.

### Task 3 cold start

- `test_blocked_bootstrap_and_paths`
- `test_experience_counts_earlier_sets_and_days`
- `test_experience_matches_model_cold_flag`
- `test_relabel_gives_fresh_history_only_in_that_season`
- `test_score_error_counts_both_teams`
- `test_through_season_keeps_earlier_seasons`

### Player–set graph models

- `test_baselines_are_symmetric_and_logged`
- `test_future_results_do_not_change_past_graphs`
- `test_gat_keeps_cold_start_player_features`
- `test_games_errors_for_both_teams`
- `test_graph_features_and_swap_symmetry`
- `test_graph_holds_only_earlier_sets_and_unlabeled_targets`
- `test_labels_and_metrics`
- `test_loaders`
- `test_player_points`
- `test_rps_orders_classes_by_team_a_share`
- `test_run_with_extras_logs_its_own_section`
- `test_run_writes_class_outputs`
- `test_run_writes_metrics_and_predictions`
- `test_swap_readout_symmetries`
- `test_swapping_teams_mirrors_every_class`

### Partner lift

- `test_calibration_strength_symmetry_and_date_batching`
- `test_csv_pipeline_flags_date_window_and_outputs`
- `test_no_same_day_or_future_leakage_and_experience_gate`
- `test_partner_order_and_team_orientation`
- `test_posterior_shrinkage_uncertainty_and_negative_lift`

### Task 2 game share

- `test_hetero_score_task`
- `test_mae_in_games`
- `test_player_graph_score_task`
- `test_runs_write_outputs_and_log`
- `test_share_models_are_team_symmetric`
- `test_standings_sum_each_side`
- `test_targets_follow_set_order`

### Score prediction

- `test_allowed_scorelines_include_zero_and_mirror_every_class`
- `test_player_totals_sum_all_three_predicted_match_points`
- `test_predictions_report_winner_loser_points_and_preserve_input`
- `test_score_prediction_respects_predicted_team_b_winner`
- `test_score_probabilities_are_normalized_and_team_symmetric`

### Temporal logic and model behavior

- `test_concat_decoder_trains_and_reloads`
- `test_future_outcomes_do_not_change_past_inputs`
- `test_loader_and_graph_export`
- `test_matchday_loader_sizes_courts_from_registry_and_reports_remainder`
- `test_matchday_predicts_all_pairings_with_both_names`
- `test_model_team_symmetries`
- `test_relations_and_elo`
- `test_results_log_replaces_only_its_section`
- `test_same_session_is_batched`
- `test_season_overlap_rejected`
- `test_training_and_saved_artifacts`
- `test_xgboost_predictions_are_team_symmetric`

### Workbook processing

- `test_actuals_match_by_teams_despite_set_order_and_team_orientation`
- `test_actuals_reject_duplicate_partnerships`
- `test_actuals_reject_illegal_scores_and_total_mismatches`
- `test_compare_rejects_missing_actual_match`
- `test_read_player_table_skips_zero_blank_and_publishing_rows`

### Ranking evaluation

- `test_expected_points_need_no_set_length`
- `test_frozen_player_never_accumulates_but_partners_do`
- `test_frozen_players_have_no_past_set_edges`
- `test_ghost_only_before_test_season`
- `test_player_graph_class_holdout_runs`
- `test_points_are_games_won_by_each_side`
