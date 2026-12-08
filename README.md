# UTC doubles GNN

Graph neural networks for a recreational doubles tennis ladder (UTC). Each week, players are
split into courts of four and play one set in each of the three possible partner pairings. From
results through the previous game day, the models predict:

| Task | Question | Main measure |
| --- | --- | --- |
| **Task 1** | Which team wins the set? | Log loss (also accuracy and ROC-AUC) |
| **Task 2** | What is the set score? A 14-class problem: who wins, 6-0 … 7-6 | Score error for both teams: (\|E[A games] − A games\| + \|E[B games] − B games\|) / 2 |
| **Task 3** | How well do the Task 1 and 2 models handle newcomers (cold start)? | Task 1 and 2 measures on sets with new players |
| **Ranking** | Can a model rank players it never saw in training? | Spearman ρ against actual points, and rank error |

Two graph formulations are compared with non-graph baselines (Elo, logistic regression,
XGBoost):

- **Player graph** (`utcgnn/models.py`): players are nodes, with teammate and opponent edges
  from earlier sets. A 2-layer R-GCN or GraphSAGE (hidden size 16) in plain PyTorch, with a sum,
  mean or concat team decoder.
- **Player–set graph** (`utcgnn/hetero_*.py`): the project proposal's heterogeneous graph,
  where players link to every earlier set they won or lost. Four layers of R-GCN, GraphSAGE or
  GATv2 in PyTorch Geometric (hidden size 32). Optional extra features: USTA NTRP ratings and
  8 AM weather.

Every model uses the same chronological season split and the same rule: a set only ever sees
results from **strictly earlier game days**. Train covers 2023 Jul–Dec through 2025 Jul–Dec,
validation is 2026 Jan–Jun and test is 2026 Jul–Dec.

## Repository layout

```
utcgnn-2026/
├── README.md               this file
├── requirements.txt        pinned CPU environment (Python 3.12)
├── requirements-colab.txt  extra packages for Google Colab (keeps Colab's GPU torch)
├── pull_weather.py         downloads LA weather per game day from Open-Meteo -> data/la_weather_*
├── data/                   inputs (see "Data")
├── utcgnn/                 the package: data loading, models, training, evaluation, CLI
├── scripts/                analysis and batch-run scripts
├── tests/                  unittest suite
├── reports/                results write-ups and generated tables (Markdown)
├── artifacts/              run outputs: checkpoints, predictions, metrics (Git-ignored)
├── docs/design_notes.md    detailed method notes and the full command reference
└── archive/                superseded or unused files, kept for reference (see archive/README.md)
```

### Package `utcgnn/`

| Area | Module | Contents |
| --- | --- | --- |
| Entry point | `__main__.py` | The `python -m utcgnn <command>` CLI (commands listed below) |
| Data | `data.py` | Loads and validates players and matches, season splits, strictly historical player-graph snapshots and features |
| | `hetero_data.py` | Builds one player–set graph per game day for PyTorch Geometric, including NTRP and weather features |
| | `sample_inputs.py` | Exports a readable sample of the exact model inputs to `data/sample_model_inputs/` |
| Models | `models.py` | Player-graph R-GCN and GraphSAGE, with sum, mean and concat decoders and the 14-class head |
| | `hetero_models.py` | Player–set R-GCN, GraphSAGE and GATv2 (`PlayerSetGNN`) |
| Training and evaluation | `experiment.py` | Task 1 player-graph training, the online evaluation protocol, Elo, logistic and games baselines, metrics and prediction files |
| | `hetero_experiment.py` | Player–set training over 5 seeds (Tasks 1 and 2) |
| | `score.py` | Task 2 as team A's game share (older formulation, kept but no longer reported) |
| | `score_class.py` | Task 2 as 14 classes: targets, loss, score-error metrics, standings |
| | `score_class_baselines.py` | Task 2 multinomial logistic regression and XGBoost |
| | `xgboost_baseline.py` | Task 1 XGBoost baseline |
| | `cold_start.py` | Task 3: rolling folds, simulated newcomers, session-blocked bootstrap, report tables |
| | `ranking.py` | Ranking evaluation with held-out "ghost" players |
| | `backfill.py` | One-off: adds team B expected games to older 14-class runs by rerunning their checkpoints |
| | `reporting.py` | Updates the results log `reports/experiments.md` |
| Prediction and utilities | `inference.py`, `matchday.py` | Load a checkpoint; predict one match or a whole game day of pairings |
| | `score_prediction.py` | Separate exact-score predictor for a game day's predictions |
| | `workbook.py` | Converts the club's weekly Excel workbook to inputs, and scores predictions against actual results |
| | `partner_lift.py` | Report of partnerships that beat their Elo expectation |

### Scripts `scripts/`

| Script | What it does |
| --- | --- |
| `task3_rolling_folds.sh` | Retrains every Task 1 and 2 model on the 4 Task 3 rolling folds, in parallel |
| `court_breakdown.py` | Rescores saved predictions on top (courts 1–2), middle (3–5) and bottom (6–8) courts |
| `season_and_experience.py` | Rescores saved predictions per test game day, and by how many earlier sets the players have |

## Data

Everything lives in `data/`. The code reads these files:

| File | Used for |
| --- | --- |
| `morphed_matches.csv` | **Main input.** One row per set: season, date, court, the four player IDs, score, winner, `validation_flags` |
| `morphed_players.xlsx` | **Main input.** Player registry: `player_id`, `pseudonym` |
| `player_usta_ratings.xlsx` | USTA NTRP rating per player (`--extra-features` only). Masked: names replaced by pseudonyms, profile URLs removed. The models read only `Player ID` and `USTA NTRP` |
| `la_weather_hourly/`, `la_daily_summary.csv` | Weather per game day, written by `pull_weather.py` (`--extra-features` only) |
| `players.csv` | ID-to-name lookup, used only to label `predict-day` and `partner_lift` output |
| `matchday_groups.csv`, `october_*_matchday_groups.csv` | Example game-day lineups for `predict-day` |
| `UTC_Current_*.xlsx`, `UTC Current Season.xlsx` | Club weekly workbooks, the input to `utcgnn.workbook` |
| `origdata/` | The original per-season result workbooks the morphed files were built from, and the unmasked ratings sheet (`origdata/player_usta_ratings.xlsx`). They contain players' real names, so they are **not pushed**: the repository holds only the masked versions (`morphed_*` with pseudonymous IDs, and the masked ratings sheet) |
| `sample_model_inputs/` | A readable snapshot of the model inputs, with its own README |

Player names are replaced by pseudonymous IDs (`P0001` …). Rows with any `validation_flags`
are left out by default (41 of 3,563 sets); `--include-flagged` keeps them. Schemas and the
game days added after October 10, 2026 are described in [data/README.md](data/README.md).

## Setup

Python 3.12; a CPU is enough.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On macOS, change `torch==2.9.1+cpu` to `torch==2.9.1` in `requirements.txt` first (the `+cpu`
build exists only for Linux and Windows). On Google Colab, install `requirements-colab.txt`
instead; see [reports/experiments.md](reports/experiments.md#running-on-google-colab).

All commands below run from the repository root. `python` means `.venv/bin/python`. Global
options go **before** the command, e.g. `python -m utcgnn --matches other.csv train`.

## Running each stage

### 1. Data preparation

The models build their graphs in memory on every run, so no preprocessing step is required.
These commands are for inspecting or refreshing the inputs:

```bash
python -m utcgnn profile --export-graph artifacts/graph   # validate the data, export graph CSVs
python -m utcgnn sample-inputs                            # snapshot of model inputs -> data/sample_model_inputs/
python pull_weather.py                                    # re-download weather for every game day
```

### 2. Training

Every training command evaluates its models on the train, validation and test seasons when it
finishes. It writes checkpoints, metrics and predictions to `artifacts/<run>/` and adds a
section to `reports/experiments.md` (`--no-log` skips this).

**Task 1: who wins**

```bash
python -m utcgnn train                          # player-graph R-GCN + GraphSAGE, sum decoder, plus Elo/logistic/games baselines -> artifacts/main
python -m utcgnn train --decoder concat         # -> artifacts/main_concat   (also: --decoder mean)
python -m utcgnn train-hetero --models rgcn sage gat                    # player–set GNNs, 5 seeds -> artifacts/hetero_<model>
python -m utcgnn train-hetero --models rgcn sage gat --extra-features   # + NTRP + weather -> artifacts/hetero_<model>_ntrp_weather
python -m utcgnn xgboost                        # -> artifacts/xgboost
```

**Task 2: set score, 14 classes**

```bash
python -m utcgnn train --task score-class                     # player graph, 5 seeds -> artifacts/main_score_class
python -m utcgnn train --task score-class --decoder concat    # -> artifacts/main_concat_score_class (also: mean)
python -m utcgnn train-hetero --models rgcn sage gat --task score-class                    # -> artifacts/hetero_<model>_score_class
python -m utcgnn train-hetero --models rgcn sage gat --task score-class --extra-features   # -> artifacts/hetero_<model>_ntrp_weather_score_class
python -m utcgnn score-class-baselines          # multinomial logistic regression + XGBoost -> artifacts/score_class_baselines
```

On a laptop CPU, the player-graph runs take minutes. Each player–set model takes about 20–30
minutes for 5 seeds, and GATv2 about 2.5 hours. `train-hetero` uses a GPU when available.
Useful options: `--seeds`, `--epochs`, `--hidden`, `--layers`, `--output`.
If you pass `--output` to `train-hetero`, train one model per command (e.g. `--models rgcn`);
otherwise the models overwrite each other's files in that folder.

The older Task 2 formulation (team A's share of games) still runs with `--task score`,
`score-baselines` and `xgboost --task score`, but it is no longer reported.

### 3. Evaluation

Test metrics for Tasks 1 and 2 come with each training run (`artifacts/<run>/metrics.json`). The
comparison across all models is [reports/model_comparison.md](reports/model_comparison.md).

**Task 3: cold start.** Needs the Task 1 and 2 runs above.

```bash
scripts/task3_rolling_folds.sh 8       # retrain all models on 4 rolling folds, 8 jobs in parallel -> artifacts/task3/rolling/
python -m utcgnn task3 rolling         # score the folds' real newcomers
python -m utcgnn task3 simulate        # erase 10 test players' history, 5 draws -> artifacts/task3/simulated/
python -m utcgnn task3 report          # -> reports/task3_tables.md
```

**Ranking evaluation.** Retrains each chosen Task 2 model with 10 players held out, over 5 draws.

```bash
python -m utcgnn ranking run --models ps_rgcn_nw pg_sage_sum ps_rgcn      # add --draw N to run draws in parallel
python -m utcgnn ranking report --models ps_rgcn_nw pg_sage_sum ps_rgcn   # -> reports/ranking_tables.md
```

The model names are defined in `utcgnn/ranking.py` (`MODELS`): `ps_` = player–set graph,
`pg_` = player graph, `_nw` = with NTRP and weather.

**Further analysis.** These rescore saved predictions without retraining.

```bash
PYTHONPATH=. python scripts/court_breakdown.py          # -> reports/court_breakdown.md
PYTHONPATH=. python scripts/season_and_experience.py    # -> reports/season_and_experience.md
```

### 4. Predicting a game day

```bash
python -m utcgnn predict --date 2026-10-17 --team-a P0002 P0074 --team-b P0009 P0063
python -m utcgnn predict-day --date 2026-11-07 --groups data/matchday_groups.csv   # -> artifacts/matchday_predictions.csv
python -m utcgnn.score_prediction                                                   # exact scores for that file
```

To go from the club's weekly workbook to predictions, and then score them against the actual
results, use `python -m utcgnn.workbook prepare` and `... evaluate`. The full example is in
[docs/design_notes.md](docs/design_notes.md#weekly-workbook-predictions-and-actual-results-comparison).
`python -m utcgnn.partner_lift` writes the partnership report to `artifacts/partner_lift/`.

### 5. Tests

```bash
python -m unittest discover -s tests -v    # 61 tests, a few seconds
```

## Outputs

| Location | Contents |
| --- | --- |
| `artifacts/<run>/` | Per run: `metrics.json`, `<split>_predictions.csv`, a checkpoint and training trace per seed, standings for Task 2 |
| `artifacts/task3/`, `artifacts/ranking/` | Task 3 folds and draws; ranking draws and `summary.json` |
| `reports/model_comparison.md` | **Main results:** every model on Tasks 1 and 2, with bootstrap comparisons |
| `reports/task3_cold_start.md`, `task3_tables.md` | Task 3 write-up and generated tables |
| `reports/ranking_evaluation.md`, `ranking_tables.md` | Ranking write-up and generated tables |
| `reports/court_breakdown.md`, `season_and_experience.md` | Insights by court group, game day and experience |
| `reports/experiments.md` | Results log, updated by every training command; also how to add an experiment |
| `reports/test_results.md` | Latest test-suite run |
| `reports/oct30_results.md` | Predictions for one real game day (October 30, 2026) compared with the actual results |
| `reports/metrics.json` | Seed-42 `train` run; the reference rows in `reports/experiments.md` are read from it |

`artifacts/` is ignored by Git, so trained checkpoints are not in the repository. Rerun the
training commands to recreate them.

## Further reading

- [docs/design_notes.md](docs/design_notes.md): how the graphs, features, decoders, baselines,
  temporal protocol, Task 2 variants, partner lift and workbook flow are built.
- [reports/experiments.md](reports/experiments.md): per-experiment results and Colab instructions.
- References: Schlichtkrull et al. (2018), *Modeling Relational Data with Graph Convolutional
  Networks*; Hamilton et al. (2017), *Inductive Representation Learning on Large Graphs*;
  Brody et al. (2022), *How Attentive are Graph Attention Networks?*
