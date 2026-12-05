Place `morphed_players.xlsx` and `morphed_matches.csv` here. The provided copies
are installed locally and ignored by Git. Source data and generated artifacts
are excluded from commits; the repository contains code and aggregate results.

Player schema: unique `player_id`, `pseudonym`. `source_count` and `source_files`
are provenance only and never predictive features.

Match schema: unique `match_id`, `season`, ISO `timestamp`, `court`, `set_number`,
`team_a_1`, `team_a_2`, `team_b_1`, `team_b_2` (registered IDs), binary
`team_a_win`, nonnegative integer `team_a_score`, `team_b_score`.
Optional `validation_flags` controls default exclusion. Other source columns
are retained in the input but never model inputs. Scores/outcomes update history
only after the entire local calendar session. Dates come from the local date
portion of timestamp, preserving UTC's session day across timezone offsets.

## Game days added after October 10, 2026

No games were played on October 17 (rain). Two later game days are appended to
`morphed_matches.csv`/`.xlsx` and `morphed_data/morphed_player_matches.csv` in the
`2026-Jul-Dec` season, so they fall in the test split:

| Game day | Lineup (team A/B order) | Results tab | Sets |
| --- | --- | --- | ---: |
| 2026-10-24 | `october_23_matchday_groups.csv` | `UTC_Current_Season_1124.xlsx` `101726` | 21 |
| 2026-10-31 | `october_30_matchday_groups.csv` | `UTC_Current_Season_1124.xlsx` `103126` | 24 |

Each results tab was identified by its court assignments matching the lineup file
(the workbook tab names do not match the game dates). The scores were checked
against the weekly games/sets totals and match the same results in the other
workbooks (`101726` in the OCT30 and Current Season workbooks; `ACTUAL_103026`).
Weather for both dates is in `la_weather_hourly/` and `la_daily_summary.csv`.

## Randomized match-day input

`predict-day` takes a CSV with one row per match and these columns:
`court,pairing,team_a_1,team_a_2,team_b_1,team_b_2`. Use as many four-player
courts as possible from the registered player list; at most three players are
left unassigned. Include three rows per court, covering all possible doubles
team splits for that court's four players. Player IDs are looked up in
`players.csv`; that file must include `player_id`, `original_name`, and
`pseudonym`.
