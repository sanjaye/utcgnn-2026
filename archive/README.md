# Archive

Files that no code reads and no current report depends on. They are kept for reference, at
their original paths below `archive/`. Archived on 2026-12-08.

| File | What it was | Why archived |
| --- | --- | --- |
| `artifacts/random_groups_predictions.csv`, `.xlsx`, `random_groups_winners.csv` | Early Task 1 winner predictions for randomly drawn groups of four (R-GCN, GraphSAGE, Elo, logistic and games baselines) | Early one-off output; nothing references it |
| `data/players_features.xlsx` | A per-player feature sheet | No code reads it. **It contains real player names**, so leave it out of any shared copy of the repository |
| `data/morphed_players.csv` | CSV copy of `data/morphed_players.xlsx` (same 113 players and columns) | Duplicate; the code reads the `.xlsx` |
| `data/morphed_matches.xlsx` | Excel copy of `data/morphed_matches.csv` (same 3,563 rows) | Duplicate; the code reads the `.csv` |
| `data/morphed_data/morphed_player_matches.csv` | The match file reshaped to one row per player per set (14,252 rows) | No code reads it |
| `reports/results.md` | The October 25, 2026 single-seed run on the earlier data | Superseded by `reports/model_comparison.md` |
