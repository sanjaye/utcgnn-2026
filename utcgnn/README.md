# `utcgnn` package

How the modules fit together. For commands, see the [main README](../README.md). Every
module begins with a docstring describing what it does.

## Pipeline

```
data/morphed_matches.csv, morphed_players.xlsx
        │
        ▼
data.py ─ load_data ─ validate, drop flagged rows, add the game day (`session`)
        │
        ▼
experiment.split_sessions ─ seasons → train / validation / test;
        │                    data.snapshots → one Snapshot per game day,
        │                    built from strictly earlier days only
        │
        ├──► Player graph:     Snapshot (features + teammate/opponent adjacency)
        │                      → models.GraphModel           trained by experiment.train_graph
        │
        ├──► Player–set graph: hetero_data.build_graphs (one HeteroData per game day,
        │                      + NTRP and weather with --extra-features)
        │                      → hetero_models.PlayerSetGNN  trained by hetero_experiment.train_one
        │
        └──► Baselines:        Elo, logistic regression, games (experiment.py), xgboost_baseline.py,
                               score_class_baselines.py
        │
        ▼
<split>_predictions.csv + metrics.json in artifacts/<run>/
        │
        ▼
cold_start.py (Task 3), ranking.py, scripts/*.py ─ rescore or retrain → reports/*.md
```

## Which file to open

| To understand or change… | Open |
| --- | --- |
| Input validation, features, the no-leakage rule | `data.py` (`load_data`, `History`, `snapshots`) |
| Player-graph architecture and decoders | `models.py` |
| Player–set graph: node and edge types, features | `hetero_data.py` (docstring lists every node and edge type) |
| Player–set architecture and the swap readout | `hetero_models.py` |
| Training loop, epoch selection, metrics | `experiment.py` (player graph), `hetero_experiment.py` (player–set) |
| Task 2 targets, the 14 classes, score error | `score_class.py` |
| Task 2 baselines | `score_class_baselines.py` |
| Task 3 cold start | `cold_start.py` |
| Ranking evaluation | `ranking.py` |
| CLI commands and their defaults | `__main__.py` |
| Game-day prediction tools | `inference.py`, `matchday.py`, `score_prediction.py`, `workbook.py` |

## Conventions used throughout

- **A set is [A1, A2, B1, B2]**: player IDs in `data.SLOTS` order; `team_a_win` is the label.
- **No leakage across days.** Every set on a game day is predicted from history up to the day
  before. That day's results are added only after the whole day.
- **Team-swap symmetry.** Every model gives P(A beats B) = 1 − P(B beats A), and in Task 2
  swapping the teams maps each score class to its mirror. The GNNs get this by construction;
  the baselines are trained on both orientations and their predictions averaged.
- **Seeds.** Player-graph Task 1 (`train`) uses one seed (42). Every other GNN run uses 5
  seeds (42–46), and the reports use the seed-averaged predictions.
- **`score.py` is the older Task 2 formulation** (team A's share of games). It still runs,
  and `score_class.py` reuses its standings helpers, but the reports use the 14-class models.
- **`backfill.py` was a one-off migration.** It added team B games to runs saved before the
  both-teams score error existed. `cold_start.py` calls it, and it skips runs that are already done.
