# Experiments

Alternative models are evaluated against the `train` models on the same data, season
splits, history-only features and online protocol. Each model is a module in `utcgnn/`
that reuses `split_sessions`, `evaluate` and `save_predictions` from
`utcgnn/experiment.py`, and runs as its own CLI command.

## Setup

From the repository root:

```bash
python3.12 -m venv .venv            # or: uv venv --python 3.12 .venv
.venv/bin/python -m pip install -r requirements.txt
```

On macOS, install `torch==2.9.1` without the `+cpu` suffix in `requirements.txt`;
that suffix only exists for Linux and Windows wheels.

## Running

Run `train` first, so the comparison table can include the GNN and baseline rows from
`reports/metrics.json`. Then run any experiment command:

```bash
.venv/bin/python -m utcgnn train --decoder concat
.venv/bin/python -m utcgnn train --decoder mean
.venv/bin/python -m utcgnn xgboost
.venv/bin/python -m utcgnn train-hetero          # PyG player–set graph; see "Running on Google Colab"
# Task 2: team A's share of games (MAE in games) and standings (Spearman)
.venv/bin/python -m utcgnn score-baselines
.venv/bin/python -m utcgnn xgboost --task score
.venv/bin/python -m utcgnn train-hetero --task score
.venv/bin/python -m utcgnn train-hetero --models gat                 # GATv2 attention, Task 1
.venv/bin/python -m utcgnn train-hetero --models gat --task score    # GATv2 attention, Task 2
.venv/bin/python -m utcgnn train-hetero --models rgcn sage gat --extra-features   # + NTRP and 8 AM weather, Task 1
.venv/bin/python -m utcgnn train-hetero --models rgcn sage gat --extra-features --task score-class   # Task 2 as 14 classes
.venv/bin/python -m utcgnn score-class-baselines   # Task 2 as 14 classes: multinomial logistic regression and XGBoost
```

| Command | Module | What it tests | Options |
| --- | --- | --- | --- |
| `train --decoder concat` | `utcgnn/models.py` | GNN team decoder that concatenates the two partners' final embeddings (2d) and applies a linear layer back to d followed by a ReLU, in place of summing them. `--decoder sum` is the original. | `--decoder` (`sum`, `concat`, `mean`), `--output` (`artifacts/main` for sum, `artifacts/main_<decoder>` otherwise), `--log`, `--no-log`, plus the usual `train` options |
| `train --decoder mean` | `utcgnn/models.py` | GNN team decoder that averages the two partners' final embeddings, then applies a d-to-d linear layer and a ReLU. Partner order cannot matter. | Same as above |
| `train-hetero` | `utcgnn/hetero_data.py`, `utcgnn/hetero_models.py`, `utcgnn/hetero_experiment.py` | The project proposal's architecture in PyTorch Geometric: one graph per match date with player, past-set and target nodes; past sets linked to players by won/lost edges, targets by side A/B edges. R-GCN (`RGCNConv`) and GraphSAGE (one `SAGEConv` per edge type), swap readout so P(A wins) = 1 − P(B wins), reported as mean ± std over seeds | `--models` (`rgcn sage`; also `gat`: one `GATv2Conv` per edge type with a learned self term), `--heads` (4, for `gat`), `--task` (`win`, or `score` for Task 2), `--seeds` (5, starting at `--seed` 42), `--epochs` (200), `--hidden` (32), `--layers` (4), `--dropout` (0.1), `--device` (`auto`), `--output` (`artifacts/hetero_<model>`), `--log`, `--no-log` |
| `train-hetero --extra-features` | `utcgnn/hetero_data.py` | The same player–set models with two outside sources: USTA NTRP and `has_ntrp` on player nodes (missing ratings filled with 0), and 8 AM temperature, relative humidity and wind speed on past-set and target nodes | `--ntrp-file` (`data/player_usta_ratings.xlsx`), `--weather-dir` (`data/la_weather_hourly`), `--output` (`artifacts/hetero_<model>_ntrp_weather`), plus the `train-hetero` options |
| `train-hetero --task score-class` | `utcgnn/score_class.py`, `utcgnn/hetero_models.py` | Task 2 as 14-class classification: team A or B wins with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6. Same graph and encoders; the readout g gives A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), so swapping the teams mirrors every class. Cross-entropy, epoch by validation class log loss. Reports class log loss, exact-score accuracy, within-one-game accuracy, win metrics from P(A wins) = Σ A-wins classes, and the binomial Task 2 metrics on the expected share | `--output` (`artifacts/hetero_<model>[_ntrp_weather]_score_class`), plus the `train-hetero` options |
| `score-class-baselines` | `utcgnn/score_class_baselines.py` | Task 2 as 14 classes with the same features as the extra-feature GNNs (5 history features, `usta_ntrp`, `has_ntrp` per player; week of season, court and 8 AM weather per set). XGBoost `multi:softprob` on per-team sum/min/max, A − B sums and set features (54 columns), tuned by randomized search; multinomial logistic regression on A − B sums, A + B sums and set features (19 columns), C by grid search. Both use grouped CV on the training seasons, swap augmentation and symmetric predictions | `--n-iter` (60), `--cv-folds` (3), `--seed` (42), `--ntrp-file`, `--weather-dir`, `--output` (`artifacts/score_class_baselines`), `--log`, `--no-log` |
| `sample-inputs` | `utcgnn/sample_inputs.py` | Not an experiment: saves the preprocessed inputs of both graphs for a few sets, to inspect what the models receive. See `data/sample_model_inputs/README.md` | `--n` (10), `--split` (`validation`), `--output` (`data/sample_model_inputs`) |
| `xgboost` | `utcgnn/xgboost_baseline.py` | Gradient-boosted trees on the 5 pre-session player features, tuned by CV on the training seasons | `--n-iter` (60), `--cv-folds` (3), `--seed` (42), `--output` (`artifacts/xgboost`), `--log` (this file), `--no-log` |
| `score-baselines` | `utcgnn/score.py` | Task 2: team A's share of games with a constant 0.5 and a binomial logistic regression (games-weighted, no intercept, swapped teams) on the team feature differences. Also writes per-player expected vs actual standings | `--output` (`artifacts/score_baselines`), `--log`, `--no-log` |
| `xgboost --task score` | `utcgnn/xgboost_baseline.py` | Task 2 XGBoost: `reg:logistic` on the share, games-weighted, same 35 features and search space, tuned by MAE in games with date-grouped CV on train | `--task` (`win`), `--output` (`artifacts/xgboost_score`), plus the `xgboost` options |
| `train-hetero --task score` | `utcgnn/hetero_experiment.py` | Task 2 with the unchanged player–set R-GCN and GraphSAGE: games-weighted BCE on the share, epoch by validation MAE in games | `--task` (`win`), `--output` (`artifacts/hetero_<model>_score`), plus the `train-hetero` options |

Global options go before the command, as for `train`:
`python -m utcgnn --include-flagged xgboost --output artifacts/xgboost_flagged --no-log`.

Each run writes `metrics.json`, per-split prediction CSVs and model diagnostics to its
output folder, and replaces its own section in the results log below. Other sections
are left as they are.

## Running on Google Colab

`train-hetero` uses the GPU when one is available (`--device auto`). Choose a GPU
runtime in Colab (Runtime → Change runtime type), then run these cells. For a private
repository, clone with a GitHub token, for example
`https://<token>@github.com/sanjaye/utcgnn-2026.git`.

```python
!git clone https://github.com/sanjaye/utcgnn-2026.git
%cd utcgnn-2026
!git checkout nithish_branch          # the branch holding this code
!pip install -q -r requirements-colab.txt
```

```python
import torch
print(torch.__version__, 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
```

```python
!python -m utcgnn train-hetero        # both models, 5 seeds; add e.g. --seeds 10 or --epochs 300
```

```python
from IPython.display import Markdown
Markdown(open('reports/experiments.md').read())
```

Install only `requirements-colab.txt` on Colab, not `requirements.txt`: its
`torch==2.9.1+cpu` pin would replace Colab's GPU build of PyTorch. The run writes
`artifacts/hetero_rgcn/` and `artifacts/hetero_sage/` and updates this file inside the
Colab copy of the repository. Download them, or copy them to Google Drive, before the
session ends. GPU results can differ slightly from CPU results and between runs,
because some GPU operations are not bit-for-bit reproducible; the spread over seeds
shows how much that matters.

## Adding an experiment

1. Add a module `utcgnn/<name>.py` with a `run_<name>(players, matches, audit, output, ...)`
   function.
2. Get data from `split_sessions()`, score with `evaluate()`, and write per-set outputs
   with `save_predictions()` (all in `utcgnn/experiment.py`).
3. Log with `log_markdown(path, '<name>', body)` from `utcgnn/reporting.py`;
   `metrics_table()` and `reference_models()` there build the comparison table.
4. Add a subcommand in `utcgnn/__main__.py` and a row to the table above.

Tune and fit only on the training seasons. Use validation only for model selection,
and never use test labels to make choices.

## Results log

Sections below are written by the commands.

<!-- results:xgboost:start -->
### XGBoost baseline (`utcgnn/xgboost_baseline.py`)

Last run: 2026-12-04 02:31 · `python -m utcgnn xgboost` · outputs in `artifacts/xgboost`

- **Data:** 3,522 sets (2,394 train, 723 validation, 405 test), same splits and online protocol as `train`.
- **Features:** 35 per set from the 5 pre-session player features: per-team sum, min and max, plus the team A − team B difference of sums. Teams are swapped in training and predictions average both orientations.
- **Tuning:** randomized search, 60 candidates, 3-fold CV on training seasons only, grouped by session date. Best CV log loss 0.5269 ± 0.0102.
- **Selected hyperparameters:** `colsample_bytree=0.7639`, `gamma=1.986`, `learning_rate=0.01285`, `max_depth=4`, `min_child_weight=15.19`, `n_estimators=490`, `reg_lambda=1.598`, `subsample=0.8518`
- **Top features by gain:** `diff_sum_game_share`, `diff_sum_elo_scaled`, `diff_sum_smoothed_win_rate`, `diff_sum_log_games_per_set`, `team_b_min_log_sets`, `team_a_min_log_sets`, `team_a_sum_game_share`, `team_b_sum_log_sets`

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | 0.7178 | 0.8079 | 0.5284 | 0.7556 | 0.8354 | 0.5023 |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Train: accuracy 0.7845, ROC-AUC 0.8684, log loss 0.4607. Validation cold-start sets (n=24): accuracy 0.6250, log loss 0.7978. The test season has 0 cold-start sets.

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`). All results are from a single seed and a single test season.
<!-- results:xgboost:end -->

<!-- results:train_concat:start -->
### GNN with concat decoder (`utcgnn/models.py`)

Last run: 2026-12-04 02:31 · `python -m utcgnn train --decoder concat` · outputs in `artifacts/main_concat`

- **Decoder:** team embedding = ReLU(Linear([z₁ ; z₂])) from 2d back to d (separate weights per partner slot). Both teams use the same decoder and the logit is score(A) − score(B).
- **Training:** 60 epochs, seed 42; selected epoch by validation log loss: R-GCN 32, GraphSAGE 55.

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **R-GCN (concat decoder)** | 0.7400 | 0.8218 | 0.5171 | 0.7630 | 0.8421 | 0.4924 |
| **GraphSAGE (concat decoder)** | 0.7400 | 0.8204 | 0.5168 | 0.7605 | 0.8471 | 0.4854 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |
| R-GCN (sum decoder, reference) | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE (sum decoder, reference) | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |

Baseline rows come from this same run. Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`). All results are from a single seed and a single test season.
<!-- results:train_concat:end -->

<!-- results:train_mean:start -->
### GNN with mean decoder (`utcgnn/models.py`)

Last run: 2026-12-04 02:31 · `python -m utcgnn train --decoder mean` · outputs in `artifacts/main_mean`

- **Decoder:** team embedding = ReLU(Linear((z₁ + z₂) / 2)), d to d (average pooling; partner order cannot matter). Both teams use the same decoder and the logit is score(A) − score(B).
- **Training:** 60 epochs, seed 42; selected epoch by validation log loss: R-GCN 53, GraphSAGE 52.

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **R-GCN (mean decoder)** | 0.7358 | 0.8237 | 0.5142 | 0.7556 | 0.8385 | 0.4948 |
| **GraphSAGE (mean decoder)** | 0.7386 | 0.8171 | 0.5214 | 0.7481 | 0.8441 | 0.4874 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |
| R-GCN (sum decoder, reference) | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE (sum decoder, reference) | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |

Baseline rows come from this same run. Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`). All results are from a single seed and a single test season.
<!-- results:train_mean:end -->

<!-- results:hetero_rgcn:start -->
### Player–set R-GCN (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 00:37 · `python -m utcgnn train-hetero --models rgcn` · cpu · 1889 s · outputs in `artifacts/hetero_rgcn`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court. Target features: week_of_season, court.
- **Model:** 4 RGCNConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 35, 45, 35, 36, 31.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set R-GCN** | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 |
| Player–set GraphSAGE | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 |
| Player–set GATv2 | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7659 ± 0.0010 | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.7011 ± 0.0031.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_rgcn:end -->

<!-- results:hetero_sage:start -->
### Player–set GraphSAGE (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 00:26 · `python -m utcgnn train-hetero --models sage` · cpu · 1208 s · outputs in `artifacts/hetero_sage`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court. Target features: week_of_season, court.
- **Model:** 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 20, 36, 31, 34, 40.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GraphSAGE** | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 |
| Player–set R-GCN | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 |
| Player–set GATv2 | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7659 ± 0.0010 | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.7108 ± 0.0128.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_sage:end -->

<!-- results:hetero_gat:start -->
### Player–set GATv2 (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 02:27 · `python -m utcgnn train-hetero --models gat` · cpu · 8493 s · outputs in `artifacts/hetero_gat`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court. Target features: week_of_season, court.
- **Model:** 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 48, 57, 38, 77, 84.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GATv2** | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7659 ± 0.0010 | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 |
| Player–set R-GCN | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 |
| Player–set GraphSAGE | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.7213 ± 0.0207.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_gat:end -->

<!-- results:score_summary:start -->
### Task 2 summary: game share and standings

Predicted share of games for team A. MAE in games is |predicted share − share| × games in the set.
ρ is Spearman correlation between expected points (predicted share × games, summed over a
player's sets) and performance-only standings (actual games won), over players with at least
5 sets in the split: **total** sums over sets; **per set** divides both by the games the
player played, giving expected vs actual share of games, which removes attendance and set length.
GNN rows are mean ± standard deviation over seeds; the others are single runs. Rebuilt after every
Task 2 command from `artifacts/score_baselines/metrics.json`, `artifacts/xgboost_score/metrics.json`, `artifacts/score_class_baselines/metrics.json`, `artifacts/main_score/metrics.json`, `artifacts/main_concat_score/metrics.json`, `artifacts/main_mean_score/metrics.json`, `artifacts/hetero_rgcn_score/metrics.json`, `artifacts/hetero_sage_score/metrics.json`, `artifacts/hetero_gat_score/metrics.json`, `artifacts/hetero_rgcn_ntrp_weather_score/metrics.json`, `artifacts/hetero_sage_ntrp_weather_score/metrics.json`, `artifacts/hetero_gat_ntrp_weather_score/metrics.json`, `artifacts/hetero_rgcn_score_class/metrics.json`, `artifacts/hetero_sage_score_class/metrics.json`, `artifacts/hetero_gat_score_class/metrics.json`, `artifacts/hetero_rgcn_ntrp_weather_score_class/metrics.json`, `artifacts/hetero_sage_ntrp_weather_score_class/metrics.json`, `artifacts/hetero_gat_ntrp_weather_score_class/metrics.json`.

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant 0.5 | 1.6452 | 0.2065 | 0.9591 | — | 1.5840 | 0.1964 | 0.9445 | — |
| Logistic regression (binomial) | 1.2654 | 0.1521 | 0.9812 | 0.8600 | 1.1861 | 0.1393 | 0.9885 | 0.8407 |
| XGBoost | 1.2899 | 0.1556 | 0.9794 | 0.8396 | 1.2022 | 0.1426 | 0.9891 | 0.8501 |
| Logistic regression (multinomial) + NTRP + weather, 14-class | 1.2623 | 0.1502 | 0.9781 | 0.8629 | 1.1843 | 0.1378 | 0.9859 | 0.8491 |
| XGBoost + NTRP + weather, 14-class | 1.2636 | 0.1534 | 0.9793 | 0.8824 | 1.1969 | 0.1422 | 0.9879 | 0.8412 |
| Player-graph R-GCN | 1.2453 ± 0.0084 | 0.1484 ± 0.0008 | 0.9760 ± 0.0012 | 0.8708 ± 0.0099 | 1.1821 ± 0.0050 | 0.1383 ± 0.0006 | 0.9792 ± 0.0035 | 0.8427 ± 0.0083 |
| Player-graph GraphSAGE | 1.2484 ± 0.0049 | 0.1490 ± 0.0005 | 0.9734 ± 0.0017 | 0.8605 ± 0.0152 | 1.1845 ± 0.0078 | 0.1384 ± 0.0009 | 0.9847 ± 0.0013 | 0.8503 ± 0.0099 |
| Player-graph R-GCN (concat decoder) | 1.2531 ± 0.0074 | 0.1492 ± 0.0010 | 0.9762 ± 0.0010 | 0.8624 ± 0.0149 | 1.1858 ± 0.0072 | 0.1383 ± 0.0008 | 0.9811 ± 0.0028 | 0.8548 ± 0.0060 |
| Player-graph GraphSAGE (concat decoder) | 1.2561 ± 0.0054 | 0.1500 ± 0.0004 | 0.9736 ± 0.0014 | 0.8617 ± 0.0218 | 1.1909 ± 0.0115 | 0.1393 ± 0.0008 | 0.9847 ± 0.0024 | 0.8554 ± 0.0133 |
| Player-graph R-GCN (mean decoder) | 1.2495 ± 0.0070 | 0.1492 ± 0.0007 | 0.9768 ± 0.0021 | 0.8646 ± 0.0230 | 1.1818 ± 0.0036 | 0.1381 ± 0.0004 | 0.9814 ± 0.0023 | 0.8574 ± 0.0072 |
| Player-graph GraphSAGE (mean decoder) | 1.2488 ± 0.0118 | 0.1493 ± 0.0015 | 0.9750 ± 0.0015 | 0.8804 ± 0.0203 | 1.1854 ± 0.0085 | 0.1386 ± 0.0008 | 0.9850 ± 0.0019 | 0.8593 ± 0.0082 |
| Player–set R-GCN | 1.2340 ± 0.0011 | 0.1470 ± 0.0006 | 0.9763 ± 0.0006 | 0.8754 ± 0.0045 | 1.1824 ± 0.0038 | 0.1383 ± 0.0003 | 0.9842 ± 0.0005 | 0.8426 ± 0.0045 |
| Player–set GraphSAGE | 1.2344 ± 0.0044 | 0.1468 ± 0.0008 | 0.9757 ± 0.0011 | 0.8667 ± 0.0047 | 1.1868 ± 0.0020 | 0.1382 ± 0.0003 | 0.9830 ± 0.0010 | 0.8470 ± 0.0023 |
| Player–set GATv2 | 1.2412 ± 0.0034 | 0.1484 ± 0.0005 | 0.9780 ± 0.0006 | 0.8659 ± 0.0063 | 1.1862 ± 0.0041 | 0.1386 ± 0.0002 | 0.9837 ± 0.0008 | 0.8501 ± 0.0029 |
| Player–set R-GCN + NTRP + weather, 14-class | 1.2406 ± 0.0090 | 0.1455 ± 0.0008 | 0.9749 ± 0.0010 | 0.8568 ± 0.0101 | 1.2213 ± 0.0063 | 0.1402 ± 0.0007 | 0.9762 ± 0.0025 | 0.8487 ± 0.0094 |
| Player–set GraphSAGE + NTRP + weather, 14-class | 1.2455 ± 0.0030 | 0.1465 ± 0.0006 | 0.9744 ± 0.0015 | 0.8409 ± 0.0092 | 1.2398 ± 0.0090 | 0.1420 ± 0.0010 | 0.9751 ± 0.0016 | 0.8463 ± 0.0056 |
| Player–set GATv2 + NTRP + weather, 14-class | 1.2455 ± 0.0060 | 0.1466 ± 0.0006 | 0.9749 ± 0.0009 | 0.8381 ± 0.0107 | 1.2218 ± 0.0130 | 0.1404 ± 0.0011 | 0.9739 ± 0.0030 | 0.8464 ± 0.0052 |

Validation has 723 sets and test 405;
68 and 56 players are ranked.
<!-- results:score_summary:end -->

<!-- results:score_baselines:start -->
### Task 2 baselines: constant and logistic regression (`utcgnn/score.py`)

Last run: 2026-12-04 00:07 · `python -m utcgnn score-baselines` · outputs in `artifacts/score_baselines`

- **Target:** team A's share of games, a / (a + b); same splits, history-only features and online protocol as Task 1.
- **Logistic regression:** binomial on games won (each set gives y=1 with weight a and y=0 with weight b), no intercept, swapped-team augmentation, on the team A − team B sums of the 5 pre-session player features. Fit on training seasons only.
- **Constant 0.5:** every set split evenly. Its total-standings ρ shows how much attendance (and set length) alone explains; its per-set ρ is undefined.
- **Data:** 2,394 train, 723 validation, 405 test sets.

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant 0.5 | 1.6452 | 0.2065 | 0.9591 | — | 1.5840 | 0.1964 | 0.9445 | — |
| Logistic regression (binomial) | 1.2654 | 0.1521 | 0.9812 | 0.8600 | 1.1861 | 0.1393 | 0.9885 | 0.8407 |

Logistic regression RMSE (games): validation 1.5138, test 1.4302. Cold-start MAE (games): validation 1.6896 (n=24), test — (n=0).
<!-- results:score_baselines:end -->

<!-- results:score_xgboost:start -->
### Task 2 XGBoost (`utcgnn/xgboost_baseline.py`)

Last run: 2026-12-04 00:09 · `python -m utcgnn xgboost --task score` · outputs in `artifacts/xgboost_score`

- **Target:** team A's share of games. `XGBRegressor(objective='reg:logistic')` on the share, weighted by games in the set; same 35 team features as the Task 1 XGBoost. Teams are swapped in training and predictions average both orientations, so share(B) = 1 − share(A).
- **Tuning:** 60 random candidates from the Task 1 search space, 3-fold CV on training seasons only, grouped by session date, scored by MAE in games. Best CV MAE 1.3223 ± 0.0242 games.
- **Selected hyperparameters:** `n_estimators=303`, `max_depth=5`, `learning_rate=0.01331`, `subsample=0.6406`, `colsample_bytree=0.8899`, `min_child_weight=33.62`, `reg_lambda=0.105`, `gamma=1.284`
- **Top features by gain:** `diff_sum_game_share`, `diff_sum_elo_scaled`, `diff_sum_log_games_per_set`, `diff_sum_smoothed_win_rate`, `team_a_min_log_sets`, `team_b_sum_log_sets`, `team_b_min_log_sets`, `team_b_max_log_games_per_set`

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 1.2899 | 0.1556 | 0.9794 | 0.8396 | 1.2022 | 0.1426 | 0.9891 | 0.8501 |

Train MAE 1.1763 games. RMSE (games): validation 1.5226, test 1.4239. Single seed, single test season.
<!-- results:score_xgboost:end -->

<!-- results:score_hetero_rgcn:start -->
### Task 2 Player–set R-GCN (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 00:38 · `python -m utcgnn train-hetero --models rgcn --task score` · cpu · 1906 s · outputs in `artifacts/hetero_rgcn_score`

- **Graph and model:** the Task 1 player–set graph and 4 RGCNConv layers, hidden size 32, dropout 0.1, unchanged from Task 1. sigmoid(f(h) − f(h̃)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games). Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs 85, 102, 83, 121, 74.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set R-GCN | 1.2340 ± 0.0011 | 0.1470 ± 0.0006 | 0.9763 ± 0.0006 | 0.8754 ± 0.0045 | 1.1824 ± 0.0038 | 0.1383 ± 0.0003 | 0.9842 ± 0.0005 | 0.8426 ± 0.0045 |

Validation cold-start MAE (n=24): 1.6615 ± 0.0262 games. Averaging the 5 seeds' predictions gives test MAE 1.1803 games, ρ total 0.9847, ρ per set 0.8418.
<!-- results:score_hetero_rgcn:end -->

<!-- results:score_hetero_sage:start -->
### Task 2 Player–set GraphSAGE (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 00:25 · `python -m utcgnn train-hetero --models sage --task score` · cpu · 1136 s · outputs in `artifacts/hetero_sage_score`

- **Graph and model:** the Task 1 player–set graph and 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1, unchanged from Task 1. sigmoid(f(h) − f(h̃)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games). Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs 60, 48, 42, 59, 62.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GraphSAGE | 1.2344 ± 0.0044 | 0.1468 ± 0.0008 | 0.9757 ± 0.0011 | 0.8667 ± 0.0047 | 1.1868 ± 0.0020 | 0.1382 ± 0.0003 | 0.9830 ± 0.0010 | 0.8470 ± 0.0023 |

Validation cold-start MAE (n=24): 1.6562 ± 0.0222 games. Averaging the 5 seeds' predictions gives test MAE 1.1851 games, ρ total 0.9827, ρ per set 0.8481.
<!-- results:score_hetero_sage:end -->

<!-- results:score_hetero_gat:start -->
### Task 2 Player–set GATv2 (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 02:30 · `python -m utcgnn train-hetero --models gat --task score` · cpu · 8635 s · outputs in `artifacts/hetero_gat_score`

- **Graph and model:** the Task 1 player–set graph and 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1, unchanged from Task 1. sigmoid(f(h) − f(h̃)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games). Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs 67, 89, 56, 165, 49.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GATv2 | 1.2412 ± 0.0034 | 0.1484 ± 0.0005 | 0.9780 ± 0.0006 | 0.8659 ± 0.0063 | 1.1862 ± 0.0041 | 0.1386 ± 0.0002 | 0.9837 ± 0.0008 | 0.8501 ± 0.0029 |

Validation cold-start MAE (n=24): 1.6416 ± 0.0084 games. Averaging the 5 seeds' predictions gives test MAE 1.1850 games, ρ total 0.9846, ρ per set 0.8591.
<!-- results:score_hetero_gat:end -->

<!-- results:hetero_ntrp_weather_summary:start -->
### Task 1 summary: adding USTA NTRP and 8 AM weather to the player–set GNNs

Run: 2026-11-30; test columns updated 2026-12-04 after the October 24 and 31 game days were added (405 test sets; training and validation numbers are unchanged) · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features` · cpu · outputs in `artifacts/hetero_<model>_ntrp_weather`

- **Player nodes (+2):** `usta_ntrp` from `data/player_usta_ratings.xlsx` (0 when missing) and `has_ntrp` (1/0). 83 of 113 registered players have a rating.
- **Past-set and target nodes (+3 each):** temperature, relative humidity and wind speed at 8 AM local time on that set's date, from `data/la_weather_hourly/` (Open-Meteo archive, `pull_weather.py`). Weather is on both set types, so a player's embedding can relate past results to the conditions they were played in.
- Everything else matches the base runs (`artifacts/hetero_<model>`): same splits, 5 seeds (42–46), architecture, hyperparameters and epoch selection by validation log loss. New features are standardized with training-season statistics only.

Mean over 5 seeds; Δ = with extras − base features. Lower log loss is better.

| Model | Features | Train log loss | Val accuracy | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | base | 0.4710 | 0.7383 | 0.5003 | 0.7605 | 0.8349 | 0.4991 |
| R-GCN | + NTRP + weather | 0.4478 | 0.7416 | 0.4992 | 0.7556 | 0.8336 | 0.5016 |
| | Δ | −0.0232 | +0.0033 | −0.0011 | −0.0049 | −0.0013 | +0.0025 |
| GraphSAGE | base | 0.4747 | 0.7364 | 0.4986 | 0.7615 | 0.8369 | 0.4960 |
| GraphSAGE | + NTRP + weather | 0.4494 | 0.7483 | 0.4986 | 0.7580 | 0.8299 | 0.5065 |
| | Δ | −0.0253 | +0.0119 | 0.0000 | −0.0035 | −0.0070 | +0.0105 |
| GATv2 | base | 0.4697 | 0.7364 | 0.4987 | 0.7659 | 0.8373 | 0.4961 |
| GATv2 | + NTRP + weather | 0.4618 | 0.7444 | 0.5029 | 0.7560 | 0.8339 | 0.5006 |
| | Δ | −0.0079 | +0.0080 | +0.0042 | −0.0099 | −0.0034 | +0.0045 |

Seed standard deviations are 0.001–0.008 for these metrics (see the per-model sections below).

Validation log loss for cold-start sets (at least one player with no history) and for established sets:

| Model | Cold start (n=24), base | Cold start, + extras | Established (n=699), base | Established, + extras |
| --- | ---: | ---: | ---: | ---: |
| R-GCN | 0.7011 | 0.6110 | 0.4934 | 0.4954 |
| GraphSAGE | 0.7108 | 0.6184 | 0.4913 | 0.4944 |
| GATv2 | 0.7213 | 0.6251 | 0.4911 | 0.4988 |

**Findings**

1. **No overall gain.** On the selection metric (validation log loss) the extras are a tie for R-GCN and GraphSAGE and slightly worse for GATv2. On test the extras are slightly worse for all three models: log loss rises by 0.003–0.011 and accuracy falls by 0.003–0.010. Only GraphSAGE's +0.011 clearly exceeds the seed spread (about 0.005). Validation accuracy rises by 0.3–1.2 points for every model, but log loss does not follow, so this is mostly sets near 0.5 moving across the threshold.
2. **Cold-start sets improve clearly.** Validation cold-start log loss falls by about 0.09 for all three models (0.70–0.72 → 0.61–0.63), far beyond the seed spread. That is where an outside skill rating should help: a new player's history features are flat defaults. The sample is small (24 sets), and the test season has no cold-start sets. Task 3 (`reports/task3_cold_start.md`) checks this on real newcomers. In its rolling folds, NTRP + weather improves first-game-day log loss by about 0.04 for GraphSAGE and GATv2 but not for R-GCN (78 sets, not reliable). With simulated newcomers who keep their rating, it gives R-GCN the best first-day log loss (0.592 against 0.609).
3. **Established sets get slightly worse.** Validation log loss rises by 0.002–0.008 for established sets, which cancels the cold-start gain overall.
4. **Training fit improves much more than validation.** Training log loss drops by 0.008–0.025, while validation barely moves. The extra columns add capacity that mostly fits the training seasons. The NTRP snapshot adds to this: most ratings are year-end 2025, so for 2023–2025 training sets they partly reflect results from after the set was played. For validation (2026 Jan–Jun) and test (2026 Jul–Dec) the snapshot predates the season, except for 3 players rated in March–June 2026.

**Caveats.** NTRP and weather are added together, so this run cannot say which source causes the cold-start gain or the established-set loss. The expectation is NTRP for the cold-start gain (weather carries no player information without history), but an NTRP-only versus weather-only ablation would be needed to confirm it.
<!-- results:hetero_ntrp_weather_summary:end -->

<!-- results:hetero_rgcn_ntrp_weather:start -->
### Player–set R-GCN + NTRP + weather (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 00:38 · `python -m utcgnn train-hetero --models rgcn --extra-features` · cpu · 1906 s · outputs in `artifacts/hetero_rgcn_ntrp_weather`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am. Target features: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am.
- **Model:** 4 RGCNConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 50, 54, 51, 39, 48.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set R-GCN + NTRP + weather** | 0.7416 ± 0.0018 | 0.8349 ± 0.0023 | 0.4992 ± 0.0034 | 0.7556 ± 0.0075 | 0.8336 ± 0.0009 | 0.5016 ± 0.0018 |
| Player–set GraphSAGE + NTRP + weather | 0.7483 ± 0.0053 | 0.8352 ± 0.0013 | 0.4986 ± 0.0020 | 0.7580 ± 0.0064 | 0.8299 ± 0.0032 | 0.5065 ± 0.0040 |
| Player–set GATv2 + NTRP + weather | 0.7444 ± 0.0033 | 0.8315 ± 0.0033 | 0.5029 ± 0.0033 | 0.7560 ± 0.0069 | 0.8339 ± 0.0014 | 0.5006 ± 0.0026 |
| Player–set R-GCN (base features) | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 |
| Player–set GraphSAGE (base features) | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 |
| Player–set GATv2 (base features) | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7659 ± 0.0010 | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.6110 ± 0.0337.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_rgcn_ntrp_weather:end -->

<!-- results:hetero_sage_ntrp_weather:start -->
### Player–set GraphSAGE + NTRP + weather (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 00:25 · `python -m utcgnn train-hetero --models sage --extra-features` · cpu · 1158 s · outputs in `artifacts/hetero_sage_ntrp_weather`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am. Target features: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am.
- **Model:** 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 47, 36, 40, 36, 32.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GraphSAGE + NTRP + weather** | 0.7483 ± 0.0053 | 0.8352 ± 0.0013 | 0.4986 ± 0.0020 | 0.7580 ± 0.0064 | 0.8299 ± 0.0032 | 0.5065 ± 0.0040 |
| Player–set R-GCN + NTRP + weather | 0.7416 ± 0.0018 | 0.8349 ± 0.0023 | 0.4992 ± 0.0034 | 0.7556 ± 0.0075 | 0.8336 ± 0.0009 | 0.5016 ± 0.0018 |
| Player–set GATv2 + NTRP + weather | 0.7444 ± 0.0033 | 0.8315 ± 0.0033 | 0.5029 ± 0.0033 | 0.7560 ± 0.0069 | 0.8339 ± 0.0014 | 0.5006 ± 0.0026 |
| Player–set R-GCN (base features) | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 |
| Player–set GraphSAGE (base features) | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 |
| Player–set GATv2 (base features) | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7659 ± 0.0010 | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.6184 ± 0.0283.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_sage_ntrp_weather:end -->

<!-- results:hetero_gat_ntrp_weather:start -->
### Player–set GATv2 + NTRP + weather (`utcgnn/hetero_models.py`)

Last run: 2026-12-04 02:29 · `python -m utcgnn train-hetero --models gat --extra-features` · cpu · 8580 s · outputs in `artifacts/hetero_gat_ntrp_weather`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am. Target features: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am.
- **Model:** 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 37, 60, 46, 48, 63.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GATv2 + NTRP + weather** | 0.7444 ± 0.0033 | 0.8315 ± 0.0033 | 0.5029 ± 0.0033 | 0.7560 ± 0.0069 | 0.8339 ± 0.0014 | 0.5006 ± 0.0026 |
| Player–set R-GCN + NTRP + weather | 0.7416 ± 0.0018 | 0.8349 ± 0.0023 | 0.4992 ± 0.0034 | 0.7556 ± 0.0075 | 0.8336 ± 0.0009 | 0.5016 ± 0.0018 |
| Player–set GraphSAGE + NTRP + weather | 0.7483 ± 0.0053 | 0.8352 ± 0.0013 | 0.4986 ± 0.0020 | 0.7580 ± 0.0064 | 0.8299 ± 0.0032 | 0.5065 ± 0.0040 |
| Player–set R-GCN (base features) | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 |
| Player–set GraphSAGE (base features) | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 |
| Player–set GATv2 (base features) | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7659 ± 0.0010 | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.6251 ± 0.0166.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| GraphSAGE | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_gat_ntrp_weather:end -->

<!-- results:score_class_summary:start -->
### Task 2 as 14-class classification: summary

Run: 2026-11-30. Test numbers were updated on 2026-12-04 after the October 24 and 31 game days were added (405 test sets). Training and validation numbers are unchanged. · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features --task score-class` · cpu · outputs in `artifacts/hetero_<model>_ntrp_weather_score_class`

- **Target:** which team wins and with which set score, giving 14 classes (A or B × 6-0, 6-1, 6-2, 6-3, 6-4, 7-5, 7-6). Every one of the 3,522 sets used fits one of them.
- **Model:** the player–set graph with NTRP and 8 AM weather features, as in the Task 1 extra-features runs. The readout g gives A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), then a softmax over 14, so swapping the teams mirrors every class. Cross-entropy loss, epoch chosen by validation class log loss, 5 seeds (42–46), other settings as before.

Mean over 5 seeds; seed standard deviations are in the per-model sections below.

| Model | Val class log loss | Test class log loss | Val exact score | Test exact score | Val within one game | Test within one game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training class frequencies | 2.5765 | 2.5660 | 0.0899 | 0.1037 | 0.2503 | 0.2568 |
| R-GCN | **2.3038** | **2.2834** | **0.1972** | 0.1733 | **0.4622** | **0.4741** |
| GraphSAGE | 2.3110 | 2.2980 | 0.1859 | 0.1595 | 0.4620 | 0.4588 |
| GATv2 | 2.3138 | 2.2893 | 0.1801 | 0.1630 | 0.4562 | 0.4637 |
| Logistic regression (multinomial) | 2.3462 | 2.2858 | 0.1743 | **0.1852** | 0.4537 | 0.4716 |
| XGBoost | 2.3532 | 2.3066 | 0.1701 | 0.1778 | 0.4412 | 0.4568 |

- **GNN rows** are means over 5 seeds. The logistic and XGBoost rows are single runs (`python -m utcgnn score-class-baselines`, same features, `artifacts/score_class_baselines`).
- **The frequency row** predicts the same distribution for every set, so its exact-score accuracy is the share of the most common class.
- **Uniform guessing** gives log loss ln 14 = 2.639.

**Secondary metric: ranked probability score (RPS).**

- The 14 classes are ordered from team A's best to worst result by A's share of games: A 6-0, A 6-1, …, A 7-6, B 7-6, …, B 6-0.
- RPS compares the predicted and actual cumulative distributions along that order. It is 0 for a perfect forecast and 1 for all probability on the opposite extreme.
- Predicting a neighbouring score costs 1/13, so near misses count as nearly right. Lower is better.

| Model | Val RPS | Test RPS |
| --- | ---: | ---: |
| Training class frequencies | 0.1752 | 0.1701 |
| R-GCN | **0.1252 ± 0.0009** | 0.1235 ± 0.0007 |
| GraphSAGE | 0.1260 ± 0.0003 | 0.1246 ± 0.0007 |
| GATv2 | 0.1266 ± 0.0007 | 0.1235 ± 0.0011 |
| Logistic regression (multinomial) | 0.1290 | **0.1213** |
| XGBoost | 0.1308 | 0.1239 |

**Player points over the season.**

- **Points:** a player's points in a set are the games their team won.
- **Protocol:** every week of a split is predicted from the results before it, with the weights fixed. Each player's predicted points are summed over the sets they played, and Spearman ρ compares predicted with actual season points.
- **Two predictions:** expected points weight each class's games by its probability; most-likely-score points use only the top class. Neither uses the actual number of games in a set.
- **Players:** the test season has 63 (56 with 5+ sets); validation has 73 (68).

| Model | Val ρ, expected | Test ρ, expected | Test ρ, most likely score | Test ρ, 5+ sets |
| --- | ---: | ---: | ---: | ---: |
| Sets played only (attendance) | 0.9635 | 0.9500 | — | 0.9297 |
| R-GCN | 0.9837 ± 0.0004 | 0.9834 ± 0.0008 | **0.9785 ± 0.0007** | 0.9766 ± 0.0012 |
| GraphSAGE | 0.9829 ± 0.0009 | 0.9829 ± 0.0009 | 0.9771 ± 0.0016 | 0.9758 ± 0.0013 |
| GATv2 | 0.9819 ± 0.0008 | 0.9821 ± 0.0004 | 0.9761 ± 0.0035 | 0.9747 ± 0.0007 |
| Logistic regression (multinomial) | 0.9835 | **0.9885** | 0.9779 | **0.9840** |
| XGBoost | **0.9858** | 0.9856 | 0.9780 | 0.9799 |

Per-player tables (sets, actual points, expected points, most-likely-score points, actual and predicted rank) are in `test_points.csv` in each GNN's output folder and in `artifacts/score_class_baselines/<model>/`.

**Who wins.** P(A wins) is the sum of the 7 A-wins probabilities. It is compared here with the Task 1 models trained on the same features:

| Model | Val accuracy | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| R-GCN, 14-class | 0.7411 | 0.4986 | 0.7595 | 0.8367 | 0.4994 |
| R-GCN, Task 1 (+ NTRP + weather) | 0.7416 | 0.4992 | 0.7556 | 0.8336 | 0.5016 |
| GraphSAGE, 14-class | 0.7433 | 0.5021 | 0.7556 | 0.8349 | 0.5016 |
| GraphSAGE, Task 1 (+ NTRP + weather) | 0.7483 | 0.4986 | 0.7580 | 0.8299 | 0.5065 |
| GATv2, 14-class | 0.7405 | 0.5060 | 0.7556 | 0.8382 | 0.4961 |
| GATv2, Task 1 (+ NTRP + weather) | 0.7444 | 0.5029 | 0.7560 | 0.8339 | 0.5006 |
| Logistic regression, 14-class | 0.7372 | 0.5149 | 0.7457 | 0.8409 | 0.4930 |
| XGBoost, 14-class | 0.7427 | 0.5255 | 0.7481 | 0.8342 | 0.5138 |

**Expected game share** is Σ P × a / (a + b). It is compared here with the binomial Task 2 models (base features, 5-seed means; the full table is in the Task 2 summary above):

| Model | Val MAE (games) | Test MAE (games) | Val ρ per set | Test ρ per set |
| --- | ---: | ---: | ---: | ---: |
| R-GCN, binomial | 1.2340 | 1.1824 | 0.8754 | 0.8426 |
| R-GCN, 14-class | 1.2406 | 1.2213 | 0.8568 | 0.8487 |
| GraphSAGE, binomial | 1.2344 | 1.1868 | 0.8667 | 0.8470 |
| GraphSAGE, 14-class | 1.2455 | 1.2398 | 0.8409 | 0.8463 |
| GATv2, binomial | 1.2412 | 1.1862 | 0.8659 | 0.8501 |
| GATv2, 14-class | 1.2455 | 1.2218 | 0.8381 | 0.8464 |
| Logistic regression, 14-class | 1.2623 | 1.1843 | 0.8629 | 0.8491 |
| XGBoost, 14-class | 1.2636 | 1.1969 | 0.8824 | 0.8412 |

**Findings**

1. **The exact score is hard to predict, but the models learn real structure.**
   - Class log loss falls from 2.57–2.58 (training frequencies) to 2.28–2.31.
   - The most likely score is exactly right 16–20% of the time, against 9–10% from always predicting the most common class.
   - It has the right winner and is within one game for each team in 44–47% of sets.
   - R-GCN is best on every class metric on validation, and on test class log loss and within-one. On test, logistic regression has the best exact score (18.5% against 17.3%) and RPS.
2. **Who wins comes out as well as from Task 1.**
   - Summing the A-wins classes gives win log loss within about ±0.005 of the Task 1 models on the same features.
   - On test it is slightly better for all three GNNs: 0.002–0.005 lower log loss and 0.003–0.005 higher ROC-AUC.
   - So the 14-class model also does the Task 1 job, with no loss.
3. **Expected game share is slightly worse than the binomial models.**
   - Test MAE is 0.04–0.05 games higher, and validation per-set ρ is 0.02–0.03 lower. Test per-set ρ is about equal (0.846–0.849 against 0.843–0.850).
   - Two differences make this comparison imperfect. The binomial models use the base features, and they are trained on exactly this quantity (the games-weighted likelihood of the share).
   - The 14-class loss spreads effort over the whole score distribution, not only the expected share.
4. **The GNNs beat the non-graph baselines on validation, but the test season is close.**
   - With the same features, R-GCN's class log loss is 0.04–0.05 lower than logistic regression and XGBoost on validation, and its win log loss is 0.016–0.027 lower.
   - On test, R-GCN's class log loss is only 0.002 below logistic regression (0.023 below XGBoost). Logistic regression has the best test win log loss (0.493), exact score and RPS.
   - On expected game share, logistic regression has the lowest test MAE of the 14-class models (1.184 games, close to the binomial R-GCN's 1.182), and XGBoost the highest validation per-set ρ (0.882). The GNNs have lower validation MAE (1.241 against 1.262).
   - The baselines are single runs on one test season, so differences of about 0.01 are within noise.
5. **XGBoost overfits the score classes.**
   - Its training exact-score accuracy is 35%, against 17–18% on validation and test.
   - The tuned model is heavily regularized (`min_child_weight` ≈ 34, learning rate 0.013), yet it still has the worst held-out class and win log loss.
   - Its top features by gain are the A − B differences of game share, Elo, games per set and win rate, then each team's maximum NTRP and the court.
6. **RPS agrees with log loss on validation, and favours logistic regression on test.**
   - Every model roughly halves the distance from the class-frequency baseline (0.175 → 0.125–0.131 on validation, 0.170 → 0.121–0.125 on test).
   - R-GCN has the lowest validation RPS. On test, logistic regression (0.1213) edges R-GCN and GATv2 (0.1235), a gap of about two to three seed standard deviations.
7. **Season points are ranked almost perfectly, but mostly because of attendance.**
   - Expected points give test ρ of 0.982–0.989 for every model, against 0.950 for ranking by sets played alone: whoever plays more sets scores more points.
   - The models add about 0.03–0.04 of ρ (about 0.05 for players with 5+ sets), and all five are within about 0.006 of each other, so this metric cannot separate them.
   - Expected points beat most-likely-score points for every model (0.982–0.989 against 0.976–0.979 on test), because the top class discards the uncertainty in each set.
   - To compare models on skill rather than attendance, the per-set ρ in the Task 2 table above is more informative (expected against actual share of games, 0.84–0.85 on test).
8. **Cold-start sets.**
   - Validation class log loss for the 24 cold-start sets is 2.34–2.39, close to the overall 2.30–2.31. This is consistent with NTRP helping new players, as in Task 1.
   - The baselines do worse there (logistic 2.50, XGBoost 2.42).
   - The test season has no cold-start sets. Task 3 (`reports/task3_cold_start.md`) evaluates these models on real and simulated newcomers.

**Caveats.**

- The binomial Task 2 models have not been rerun with NTRP and weather (`--task score --extra-features`), so the share comparison mixes the change of formulation with the change of features.
- The score classes are treated as unordered. An ordinal loss could use the fact that 6-4 is closer to 6-3 than to 6-0.
<!-- results:score_class_summary:end -->

<!-- results:score_class_hetero_rgcn_ntrp_weather:start -->
### Task 2 (14 classes) Player–set R-GCN + NTRP + weather (`utcgnn/score_class.py`)

Last run: 2026-12-04 00:37 · `python -m utcgnn train-hetero --models rgcn --task score-class --extra-features` · cpu · 1902 s · outputs in `artifacts/hetero_rgcn_ntrp_weather_score_class`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6.
- **Graph and model:** the Task 1 player–set graph (player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp; past-set: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am; target: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am) and 4 RGCNConv layers, hidden size 32, dropout 0.1. Readout g: A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), softmax over 14, so swapping the teams maps each class to its mirror.
- **Training:** 14-class cross-entropy, full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation class log loss. Seeds 42, 43, 44, 45, 46; selected epochs 61, 60, 47, 60, 52.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds. Win metrics use P(A wins) = the sum of the 7 A-wins probabilities. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games. Points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split), each date predicted from the results before it.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.2343 ± 0.0067 | 2.3038 ± 0.0050 | 2.2834 ± 0.0070 |
| RPS (secondary) | 0.1195 ± 0.0006 | 0.1252 ± 0.0009 | 0.1235 ± 0.0007 |
| Exact score accuracy | 0.2047 ± 0.0062 | 0.1972 ± 0.0111 | 0.1733 ± 0.0111 |
| Within one game | 0.4744 ± 0.0052 | 0.4622 ± 0.0104 | 0.4741 ± 0.0114 |
| Win accuracy | 0.7909 ± 0.0031 | 0.7411 ± 0.0033 | 0.7595 ± 0.0092 |
| Win ROC-AUC | 0.8698 ± 0.0015 | 0.8353 ± 0.0036 | 0.8367 ± 0.0023 |
| Win log loss | 0.4517 ± 0.0022 | 0.4986 ± 0.0048 | 0.4994 ± 0.0029 |
| |E[A games] − A games| | 1.2173 ± 0.0039 | 1.2792 ± 0.0061 | 1.1790 ± 0.0079 |
| Points ρ, all players (expected points) | 0.9983 ± 0.0001 | 0.9837 ± 0.0004 | 0.9834 ± 0.0008 |
| Points ρ, all players (most likely score) | 0.9955 ± 0.0004 | 0.9706 ± 0.0025 | 0.9785 ± 0.0007 |
| Points ρ, players with 5+ sets (expected points) | 0.9980 ± 0.0001 | 0.9800 ± 0.0005 | 0.9766 ± 0.0012 |

Ranking players by sets played alone gives points ρ 0.9500 over all 63 players and 0.9297 over the 56 with 5+ sets (test). Seed-averaged model, test points ρ: 0.9842 (expected), 0.9810 (most likely score); per-player table in `artifacts/hetero_rgcn_ntrp_weather_score_class/test_points.csv`.

Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5660 (test). Validation cold-start class log loss (n=24): 2.3859 ± 0.0177.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set R-GCN + NTRP + weather, 14-class | 1.2406 ± 0.0090 | 0.1455 ± 0.0008 | 0.9749 ± 0.0010 | 0.8568 ± 0.0101 | 1.2213 ± 0.0063 | 0.1402 ± 0.0007 | 0.9762 ± 0.0025 | 0.8487 ± 0.0094 |
<!-- results:score_class_hetero_rgcn_ntrp_weather:end -->

<!-- results:score_class_hetero_sage_ntrp_weather:start -->
### Task 2 (14 classes) Player–set GraphSAGE + NTRP + weather (`utcgnn/score_class.py`)

Last run: 2026-12-04 00:25 · `python -m utcgnn train-hetero --models sage --task score-class --extra-features` · cpu · 1153 s · outputs in `artifacts/hetero_sage_ntrp_weather_score_class`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6.
- **Graph and model:** the Task 1 player–set graph (player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp; past-set: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am; target: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am) and 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1. Readout g: A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), softmax over 14, so swapping the teams maps each class to its mirror.
- **Training:** 14-class cross-entropy, full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation class log loss. Seeds 42, 43, 44, 45, 46; selected epochs 45, 51, 50, 39, 40.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds. Win metrics use P(A wins) = the sum of the 7 A-wins probabilities. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games. Points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split), each date predicted from the results before it.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.2486 ± 0.0091 | 2.3110 ± 0.0028 | 2.2980 ± 0.0067 |
| RPS (secondary) | 0.1211 ± 0.0012 | 0.1260 ± 0.0003 | 0.1246 ± 0.0007 |
| Exact score accuracy | 0.2019 ± 0.0047 | 0.1859 ± 0.0104 | 0.1595 ± 0.0160 |
| Within one game | 0.4680 ± 0.0071 | 0.4620 ± 0.0076 | 0.4588 ± 0.0131 |
| Win accuracy | 0.7829 ± 0.0023 | 0.7433 ± 0.0017 | 0.7556 ± 0.0049 |
| Win ROC-AUC | 0.8655 ± 0.0034 | 0.8320 ± 0.0021 | 0.8349 ± 0.0012 |
| Win log loss | 0.4581 ± 0.0049 | 0.5021 ± 0.0020 | 0.5016 ± 0.0015 |
| |E[A games] − A games| | 1.2391 ± 0.0125 | 1.2906 ± 0.0076 | 1.1938 ± 0.0056 |
| Points ρ, all players (expected points) | 0.9979 ± 0.0001 | 0.9829 ± 0.0009 | 0.9829 ± 0.0009 |
| Points ρ, all players (most likely score) | 0.9946 ± 0.0005 | 0.9659 ± 0.0039 | 0.9771 ± 0.0016 |
| Points ρ, players with 5+ sets (expected points) | 0.9976 ± 0.0002 | 0.9790 ± 0.0012 | 0.9758 ± 0.0013 |

Ranking players by sets played alone gives points ρ 0.9500 over all 63 players and 0.9297 over the 56 with 5+ sets (test). Seed-averaged model, test points ρ: 0.9825 (expected), 0.9780 (most likely score); per-player table in `artifacts/hetero_sage_ntrp_weather_score_class/test_points.csv`.

Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5660 (test). Validation cold-start class log loss (n=24): 2.3689 ± 0.0453.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GraphSAGE + NTRP + weather, 14-class | 1.2455 ± 0.0030 | 0.1465 ± 0.0006 | 0.9744 ± 0.0015 | 0.8409 ± 0.0092 | 1.2398 ± 0.0090 | 0.1420 ± 0.0010 | 0.9751 ± 0.0016 | 0.8463 ± 0.0056 |
<!-- results:score_class_hetero_sage_ntrp_weather:end -->

<!-- results:score_class_hetero_gat_ntrp_weather:start -->
### Task 2 (14 classes) Player–set GATv2 + NTRP + weather (`utcgnn/score_class.py`)

Last run: 2026-12-04 02:30 · `python -m utcgnn train-hetero --models gat --task score-class --extra-features` · cpu · 8642 s · outputs in `artifacts/hetero_gat_ntrp_weather_score_class`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6.
- **Graph and model:** the Task 1 player–set graph (player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp; past-set: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am; target: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am) and 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1. Readout g: A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), softmax over 14, so swapping the teams maps each class to its mirror.
- **Training:** 14-class cross-entropy, full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation class log loss. Seeds 42, 43, 44, 45, 46; selected epochs 62, 67, 66, 51, 60.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds. Win metrics use P(A wins) = the sum of the 7 A-wins probabilities. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games. Points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split), each date predicted from the results before it.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.2857 ± 0.0163 | 2.3138 ± 0.0075 | 2.2893 ± 0.0073 |
| RPS (secondary) | 0.1250 ± 0.0021 | 0.1266 ± 0.0007 | 0.1235 ± 0.0011 |
| Exact score accuracy | 0.1860 ± 0.0036 | 0.1801 ± 0.0097 | 0.1630 ± 0.0088 |
| Within one game | 0.4584 ± 0.0051 | 0.4562 ± 0.0082 | 0.4637 ± 0.0128 |
| Win accuracy | 0.7711 ± 0.0053 | 0.7405 ± 0.0019 | 0.7556 ± 0.0031 |
| Win ROC-AUC | 0.8538 ± 0.0064 | 0.8273 ± 0.0019 | 0.8382 ± 0.0024 |
| Win log loss | 0.4757 ± 0.0093 | 0.5060 ± 0.0025 | 0.4961 ± 0.0043 |
| |E[A games] − A games| | 1.2765 ± 0.0247 | 1.3076 ± 0.0111 | 1.1938 ± 0.0069 |
| Points ρ, all players (expected points) | 0.9974 ± 0.0004 | 0.9819 ± 0.0008 | 0.9821 ± 0.0004 |
| Points ρ, all players (most likely score) | 0.9946 ± 0.0011 | 0.9678 ± 0.0041 | 0.9761 ± 0.0035 |
| Points ρ, players with 5+ sets (expected points) | 0.9970 ± 0.0005 | 0.9778 ± 0.0010 | 0.9747 ± 0.0007 |

Ranking players by sets played alone gives points ρ 0.9500 over all 63 players and 0.9297 over the 56 with 5+ sets (test). Seed-averaged model, test points ρ: 0.9817 (expected), 0.9756 (most likely score); per-player table in `artifacts/hetero_gat_ntrp_weather_score_class/test_points.csv`.

Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5660 (test). Validation cold-start class log loss (n=24): 2.3425 ± 0.0121.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GATv2 + NTRP + weather, 14-class | 1.2455 ± 0.0060 | 0.1466 ± 0.0006 | 0.9749 ± 0.0009 | 0.8381 ± 0.0107 | 1.2218 ± 0.0130 | 0.1404 ± 0.0011 | 0.9739 ± 0.0030 | 0.8464 ± 0.0052 |
<!-- results:score_class_hetero_gat_ntrp_weather:end -->

<!-- results:score_class_baselines:start -->
### Task 2 (14 classes) baselines: multinomial logistic regression and XGBoost (`utcgnn/score_class_baselines.py`)

Last run: 2026-12-04 00:10 · `python -m utcgnn score-class-baselines` · outputs in `artifacts/score_class_baselines`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6, as for the 14-class GNNs.
- **Features:** 7 per player (the 5 pre-session history features, `usta_ntrp`, `has_ntrp`) and 5 per set (week of season, court, 8 AM temperature, humidity and wind). XGBoost: per-team sum, min and max, the A − B difference of sums and the set features (54 columns). Logistic regression: standardized A − B sums, A + B sums and the set features (19 columns).
- **Symmetry:** trained on every set as listed and with the teams swapped (labels mirrored); predictions average both orientations, so swapping the teams mirrors every class exactly.
- **Tuning (training seasons only, 3-fold CV grouped by session date, log loss):** logistic C = 0.1 (CV log loss 2.3913); XGBoost 60 random candidates from the Task 1 search space, best CV log loss 2.3966 ± 0.0110, selected `colsample_bytree=0.8899`, `gamma=1.284`, `learning_rate=0.01331`, `max_depth=5`, `min_child_weight=33.62`, `n_estimators=303`, `reg_lambda=0.105`, `subsample=0.6406`.
- **Top XGBoost features by gain:** `diff_sum_game_share`, `diff_sum_elo_scaled`, `diff_sum_log_games_per_set`, `diff_sum_smoothed_win_rate`, `team_a_max_usta_ntrp`, `team_b_max_usta_ntrp`, `team_b_sum_log_games_per_set`, `court`

Multinomial logistic regression (single run):

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.3302 ± 0.0000 | 2.3462 ± 0.0000 | 2.2858 ± 0.0000 |
| RPS (secondary) | 0.1347 ± 0.0000 | 0.1290 ± 0.0000 | 0.1213 ± 0.0000 |
| Exact score accuracy | 0.1901 ± 0.0000 | 0.1743 ± 0.0000 | 0.1852 ± 0.0000 |
| Within one game | 0.4336 ± 0.0000 | 0.4537 ± 0.0000 | 0.4716 ± 0.0000 |
| Win accuracy | 0.7381 ± 0.0000 | 0.7372 ± 0.0000 | 0.7457 ± 0.0000 |
| Win ROC-AUC | 0.8185 ± 0.0000 | 0.8207 ± 0.0000 | 0.8409 ± 0.0000 |
| Win log loss | 0.5209 ± 0.0000 | 0.5149 ± 0.0000 | 0.4930 ± 0.0000 |
| |E[A games] − A games| | 1.3798 ± 0.0000 | 1.3537 ± 0.0000 | 1.2023 ± 0.0000 |
| Points ρ, all players (expected points) | 0.9959 ± 0.0000 | 0.9835 ± 0.0000 | 0.9885 ± 0.0000 |
| Points ρ, all players (most likely score) | 0.9931 ± 0.0000 | 0.9665 ± 0.0000 | 0.9779 ± 0.0000 |
| Points ρ, players with 5+ sets (expected points) | 0.9953 ± 0.0000 | 0.9797 ± 0.0000 | 0.9840 ± 0.0000 |

XGBoost (single run):

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.1387 ± 0.0000 | 2.3532 ± 0.0000 | 2.3066 ± 0.0000 |
| RPS (secondary) | 0.1299 ± 0.0000 | 0.1308 ± 0.0000 | 0.1239 ± 0.0000 |
| Exact score accuracy | 0.3500 ± 0.0000 | 0.1701 ± 0.0000 | 0.1778 ± 0.0000 |
| Within one game | 0.4975 ± 0.0000 | 0.4412 ± 0.0000 | 0.4568 ± 0.0000 |
| Win accuracy | 0.7494 ± 0.0000 | 0.7427 ± 0.0000 | 0.7481 ± 0.0000 |
| Win ROC-AUC | 0.8355 ± 0.0000 | 0.8236 ± 0.0000 | 0.8342 ± 0.0000 |
| Win log loss | 0.5129 ± 0.0000 | 0.5255 ± 0.0000 | 0.5138 ± 0.0000 |
| |E[A games] − A games| | 1.3962 ± 0.0000 | 1.4250 ± 0.0000 | 1.2844 ± 0.0000 |
| Points ρ, all players (expected points) | 0.9956 ± 0.0000 | 0.9858 ± 0.0000 | 0.9856 ± 0.0000 |
| Points ρ, all players (most likely score) | 0.9936 ± 0.0000 | 0.9623 ± 0.0000 | 0.9780 ± 0.0000 |
| Points ρ, players with 5+ sets (expected points) | 0.9949 ± 0.0000 | 0.9824 ± 0.0000 | 0.9799 ± 0.0000 |

The ± values are 0: these are single deterministic runs. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games; points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split). Ranking players by sets played alone gives points ρ 0.9500 over all 63 players and 0.9297 over the 56 with 5+ sets (test); per-player tables in `artifacts/score_class_baselines/<model>/test_points.csv`. Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5660 (test). Validation cold-start class log loss (n=24): logistic 2.5049, XGBoost 2.4204.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (multinomial) + NTRP + weather, 14-class | 1.2623 | 0.1502 | 0.9781 | 0.8629 | 1.1843 | 0.1378 | 0.9859 | 0.8491 |
| XGBoost + NTRP + weather, 14-class | 1.2636 | 0.1534 | 0.9793 | 0.8824 | 1.1969 | 0.1422 | 0.9879 | 0.8412 |
<!-- results:score_class_baselines:end -->

<!-- results:train_sum:start -->
### GNN with sum decoder (`utcgnn/models.py`)

Last run: 2026-12-04 00:06 · `python -m utcgnn train` · outputs in `artifacts/main`

- **Decoder:** team embedding = z₁ + z₂ (partner order cannot matter). Both teams use the same decoder and the logit is score(A) − score(B).
- **Training:** 60 epochs, seed 42; selected epoch by validation log loss: R-GCN 54, GraphSAGE 52.

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **R-GCN (sum decoder)** | 0.7358 | 0.8236 | 0.5154 | 0.7432 | 0.8372 | 0.4950 |
| **GraphSAGE (sum decoder)** | 0.7455 | 0.8224 | 0.5147 | 0.7728 | 0.8464 | 0.4841 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7383 | 0.8321 | 0.5125 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7531 | 0.8399 | 0.4934 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4914 | 0.4825 | 0.7100 |

Baseline rows come from this same run. All results are from a single seed and a single test season.
<!-- results:train_sum:end -->

<!-- results:task3_cold_start:start -->
### Task 3: cold-start players (`utcgnn/cold_start.py`)

Run: 2026-12-04 · `scripts/task3_rolling_folds.sh 8`, `python -m utcgnn task3 rolling`, `python -m utcgnn task3 simulate`, `python -m utcgnn task3 report` · full write-up in `reports/task3_cold_start.md`, all tables and metrics in `reports/task3_tables.md`

**Setup.**

- The 2026 Jul–Dec test season has no new players, so Task 3 uses two other test beds:
  - **(A)** Four rolling folds whose test seasons (2024 Jul–Dec to 2026 Jan–Jun) contain 36 real newcomers. Every model is retrained on each fold.
  - **(B)** The Task 1/2 models, with the history of 10 random test-season players erased (5 draws).
- Groups: sets with a player on their first game day (no history) or within their first 3 game days.
- Task 1/2 artifacts and results are unchanged.

Task 1 best model per group (accuracy / ROC-AUC / log loss; a coin flip scores 0.5 / 0.5 / 0.693):

| Group | Best by log loss | Best accuracy | Best ROC-AUC |
| --- | --- | --- | --- |
| A, first game day (n=78) | XGBoost 0.654 / 0.639 / 0.701 | XGBoost 0.654 | Player–set GATv2 + NTRP + weather 0.658 |
| A, first 3 game days (n=246) | **Player–set R-GCN 0.702 / 0.761 / 0.604** | Player–set R-GCN 0.702 | Player–set R-GCN 0.761 |
| A, established (n=2,145) | Player-graph GraphSAGE 0.760 / 0.843 / 0.492 | Player–set GraphSAGE 0.765 | Player-graph R-GCN (concat) 0.844 |
| B, first game day (n=126) | Player–set R-GCN + NTRP + weather 0.705 / 0.782 / 0.592 | Player–set GraphSAGE / GATv2 + NTRP + weather 0.708 | Player–set GraphSAGE + NTRP + weather 0.784 |
| B, first 3 game days (n=330) | Player–set GraphSAGE 0.716 / 0.804 / 0.540 | Player–set R-GCN + NTRP + weather 0.727 | Player–set R-GCN + NTRP + weather 0.809 |

Task 2 best model per group, 14-class models only (updated 2026-12-05). The measure is the score error for both teams, (|E[A games] − A games| + |E[B games] − B games|) / 2; a constant forecast of the score frequencies scores 1.90, 1.90 and 1.83 on A's first day, first 3 days and established sets:

| Group | Best by score error, both teams |
| --- | --- |
| A, first game day | Player–set GATv2 + NTRP + weather, 1.631 (constant forecast 1.90) |
| A, first 3 game days | **Four player–set models tie: GraphSAGE + NTRP + weather 1.481, R-GCN 1.483, R-GCN + NTRP + weather 1.485, GraphSAGE 1.487** (bootstrap 53–62%; best player-graph model 1.514; logistic 1.599) |
| A, established | Player-graph R-GCN, mean decoder, 1.250 (player–set R-GCN 1.260; bootstrap 99%) |
| B, first game day | Player–set GATv2 + NTRP + weather, 1.377 (R-GCN / GraphSAGE + NTRP + weather 1.380 / 1.383) |
| B, first 3 game days | Player–set R-GCN + NTRP + weather, 1.273 (player–set R-GCN 1.281; bootstrap 75%) |

**Best overall for cold starts: the player–set models.** On real newcomers' first 3 game days the player–set R-GCN is best on log loss, accuracy and AUC (Task 1), and it ties with three other player–set models on the Task 2 score error.

**Why it wins.**

- Past-set nodes give a newcomer's actual results (score and recency) after a single game day.
- The player-graph models and the baselines see only smoothed averages.
- The player-graph GNNs are also unstable for players with no history: B first-day log loss is 0.69–0.76, with a seed spread of ±0.05–0.07.

**The first game day is close to chance.**

- On a real newcomer's first day, no model beats a coin flip in log loss, and AUC is only 0.59–0.66.
- The predictions are too confident about a player of unknown level, rather than biased: newcomer sides won 57%, and the models predict 0.47–0.62 for them.
<!-- results:task3_cold_start:end -->

<!-- results:score_player_graph_sum:start -->
### Task 2 player-graph GNNs, sum decoder (`utcgnn/score.py`, `utcgnn/models.py`)

Last run: 2026-12-04 22:47 · `python -m utcgnn train --task score --decoder sum` · outputs in `artifacts/main_score`

- **Graph and model:** the Task 1 player graph (teammate and opponent relations, the 5 pre-session player features), R-GCN and GraphSAGE with the sum decoder, unchanged from Task 1. sigmoid(score(A) − score(B)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games), as for the player–set GNNs. Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 60 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs: Player-graph R-GCN 51, 26, 60, 26, 54; Player-graph GraphSAGE 35, 36, 41, 38, 9.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player-graph R-GCN | 1.2453 ± 0.0084 | 0.1484 ± 0.0008 | 0.9760 ± 0.0012 | 0.8708 ± 0.0099 | 1.1821 ± 0.0050 | 0.1383 ± 0.0006 | 0.9792 ± 0.0035 | 0.8427 ± 0.0083 |
| Player-graph GraphSAGE | 1.2484 ± 0.0049 | 0.1490 ± 0.0005 | 0.9734 ± 0.0017 | 0.8605 ± 0.0152 | 1.1845 ± 0.0078 | 0.1384 ± 0.0009 | 0.9847 ± 0.0013 | 0.8503 ± 0.0099 |

RMSE (games), test: Player-graph R-GCN 1.4403 ± 0.0074; Player-graph GraphSAGE 1.4302 ± 0.0060.
<!-- results:score_player_graph_sum:end -->

<!-- results:score_player_graph_concat:start -->
### Task 2 player-graph GNNs, concat decoder (`utcgnn/score.py`, `utcgnn/models.py`)

Last run: 2026-12-04 22:47 · `python -m utcgnn train --task score --decoder concat` · outputs in `artifacts/main_concat_score`

- **Graph and model:** the Task 1 player graph (teammate and opponent relations, the 5 pre-session player features), R-GCN and GraphSAGE with the concat decoder, unchanged from Task 1. sigmoid(score(A) − score(B)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games), as for the player–set GNNs. Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 60 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs: Player-graph R-GCN 27, 15, 49, 26, 56; Player-graph GraphSAGE 19, 60, 59, 45, 14.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player-graph R-GCN (concat decoder) | 1.2531 ± 0.0074 | 0.1492 ± 0.0010 | 0.9762 ± 0.0010 | 0.8624 ± 0.0149 | 1.1858 ± 0.0072 | 0.1383 ± 0.0008 | 0.9811 ± 0.0028 | 0.8548 ± 0.0060 |
| Player-graph GraphSAGE (concat decoder) | 1.2561 ± 0.0054 | 0.1500 ± 0.0004 | 0.9736 ± 0.0014 | 0.8617 ± 0.0218 | 1.1909 ± 0.0115 | 0.1393 ± 0.0008 | 0.9847 ± 0.0024 | 0.8554 ± 0.0133 |

RMSE (games), test: Player-graph R-GCN 1.4480 ± 0.0129; Player-graph GraphSAGE 1.4413 ± 0.0207.
<!-- results:score_player_graph_concat:end -->

<!-- results:score_player_graph_mean:start -->
### Task 2 player-graph GNNs, mean decoder (`utcgnn/score.py`, `utcgnn/models.py`)

Last run: 2026-12-04 22:47 · `python -m utcgnn train --task score --decoder mean` · outputs in `artifacts/main_mean_score`

- **Graph and model:** the Task 1 player graph (teammate and opponent relations, the 5 pre-session player features), R-GCN and GraphSAGE with the mean decoder, unchanged from Task 1. sigmoid(score(A) − score(B)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games), as for the player–set GNNs. Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 60 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs: Player-graph R-GCN 26, 36, 60, 29, 45; Player-graph GraphSAGE 57, 52, 17, 20, 22.
- **Data:** 2,394 train, 723 validation, 405 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player-graph R-GCN (mean decoder) | 1.2495 ± 0.0070 | 0.1492 ± 0.0007 | 0.9768 ± 0.0021 | 0.8646 ± 0.0230 | 1.1818 ± 0.0036 | 0.1381 ± 0.0004 | 0.9814 ± 0.0023 | 0.8574 ± 0.0072 |
| Player-graph GraphSAGE (mean decoder) | 1.2488 ± 0.0118 | 0.1493 ± 0.0015 | 0.9750 ± 0.0015 | 0.8804 ± 0.0203 | 1.1854 ± 0.0085 | 0.1386 ± 0.0008 | 0.9850 ± 0.0019 | 0.8593 ± 0.0082 |

RMSE (games), test: Player-graph R-GCN 1.4332 ± 0.0082; Player-graph GraphSAGE 1.4312 ± 0.0124.
<!-- results:score_player_graph_mean:end -->

<!-- results:ranking_evaluation:start -->
### Ranking evaluation: players held out of training (`utcgnn/ranking.py`)

Run: 2026-12-05 · `python -m utcgnn ranking run --models ps_rgcn_nw pg_sage_sum ps_rgcn` (via `artifacts/ranking/run_both_teams.sh`; `ps_rgcn` reused from the earlier run), `python -m utcgnn ranking report --models ps_rgcn_nw pg_sage_sum ps_rgcn` · write-up in `reports/ranking_evaluation.md`, tables in `reports/ranking_tables.md`

**Setup.**

- Models: the top three Task 2 models (14-class, by test score error for both teams), each retrained for 5 draws.
- Each draw holds out 10 test-season players (2 from each fifth of the career ladder) from training entirely.
  - Before the test season, their sets use a frozen ghost ID with no history and no graph edges.
  - Those sets get the ignored label in the loss and are left out of the epoch choice.
- Predicted points: expected games won per set from the class probabilities; no set lengths.
- Ground truth: test-season points (games won per set).

| Model | ρ points, held out / full history | ρ per set, held out / full history | Rank error (of 63), held out / full history |
| --- | --- | --- | --- |
| Player–set R-GCN + NTRP + weather | 0.944 / 0.954 | 0.811 / 0.845 | 3.1 / 2.4 |
| Player-graph GraphSAGE, sum | 0.956 / 0.973 | 0.876 / 0.838 | 3.2 / 2.3 |
| Player–set R-GCN | 0.947 / 0.954 | 0.828 / 0.838 | 3.3 / 2.6 |
| Sets played only | 0.882 | — | 4.9 |

**Findings.**

- Holding players out costs at most 0.02 of points ρ and 0.6–1.0 rank places; per-set ρ moves by less than its spread across draws.
- The three models are indistinguishable.
- Two player-graph GraphSAGE retrainings (of 25) chose the 60-epoch cap.
- Superseded: the share-model version, and the team-A-error top three (player-graph R-GCN sum / mean, player–set R-GCN; held-out rank error 3.3 each), kept in `artifacts/ranking/summary_team_a_top3.json`.
<!-- results:ranking_evaluation:end -->

<!-- results:task2_class_summary:start -->
### Task 2 reported as 14 classes only (summary)

Run: 2026-12-05 · `python -m utcgnn train --task score-class [--decoder concat|mean] --no-log`, `python -m utcgnn train-hetero --models rgcn sage gat --task score-class --no-log`, plus the existing `--extra-features` 14-class runs and `score-class-baselines`

**What changed.**

- From 2026-12-05, Task 2 is reported with the 14-class models only. They are trained on class log loss and chosen by validation class log loss.
- **Main measure (from 2026-12-05, second change):** the score error for both teams, (|E[A games] − A games| + |E[B games] − B games|) / 2, in games per team. It needs no set length. It replaced the error in team A games alone. The GNNs' team B games were added by rerunning each saved checkpoint (`utcgnn/backfill.py`), which had to reproduce the saved P(A wins) and team A games to 1e-5; no model was retrained.
- **New models:**
  - player-graph R-GCN and GraphSAGE with a 14-class head (each decoder, base features);
  - player–set R-GCN, GraphSAGE and GATv2 as 14-class models with base features.
- The share-of-games sections in this log (binomial runs, `score_summary`) are kept as a record but are no longer used in Task 2 reporting.

| Model | Architecture | Features | Seeds | Test score error, both teams | Val score error, both teams | Test MAE, team A games | Test MAE, team B games | Test class log loss | Val class log loss | Test RPS | Test exact score | Test within one game | Test points ρ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (multinomial) | Baseline | + NTRP + weather | 1 | 1.2348 | 1.3189 | 1.2023 | 1.2674 | 2.2858 | 2.3462 | 0.1213 | **0.1852** | 0.4716 | **0.9885** |
| XGBoost | Baseline | + NTRP + weather | 1 | 1.3110 | 1.3850 | 1.2844 | 1.3375 | 2.3066 | 2.3532 | 0.1239 | 0.1778 | 0.4568 | 0.9856 |
| R-GCN | GNN: player graph | base | 5 | 1.2136 ± 0.0102 | 1.2727 ± 0.0119 | **1.1677 ± 0.0127** | 1.2595 ± 0.0077 | 2.2785 ± 0.0050 | 2.3233 ± 0.0084 | 0.1226 ± 0.0008 | 0.1625 ± 0.0067 | 0.4790 ± 0.0068 | 0.9809 ± 0.0003 |
| GraphSAGE | GNN: player graph | base | 5 | 1.2125 ± 0.0121 | 1.2847 ± 0.0109 | 1.1722 ± 0.0115 | 1.2528 ± 0.0132 | **2.2661 ± 0.0029** | 2.3250 ± 0.0028 | **0.1206 ± 0.0005** | 0.1644 ± 0.0082 | 0.4790 ± 0.0041 | 0.9853 ± 0.0012 |
| R-GCN (concat decoder) | GNN: player graph | base | 5 | 1.2161 ± 0.0032 | 1.2759 ± 0.0051 | 1.1727 ± 0.0044 | 1.2594 ± 0.0029 | 2.2868 ± 0.0071 | 2.3311 ± 0.0028 | 0.1226 ± 0.0007 | 0.1669 ± 0.0183 | 0.4681 ± 0.0209 | 0.9829 ± 0.0001 |
| GraphSAGE (concat decoder) | GNN: player graph | base | 5 | 1.2210 ± 0.0063 | 1.2902 ± 0.0044 | 1.1816 ± 0.0078 | 1.2604 ± 0.0056 | 2.2691 ± 0.0024 | 2.3222 ± 0.0042 | 0.1209 ± 0.0004 | 0.1600 ± 0.0156 | 0.4662 ± 0.0048 | 0.9859 ± 0.0012 |
| R-GCN (mean decoder) | GNN: player graph | base | 5 | 1.2143 ± 0.0136 | 1.2729 ± 0.0109 | 1.1710 ± 0.0145 | 1.2576 ± 0.0129 | 2.2749 ± 0.0056 | 2.3220 ± 0.0004 | 0.1222 ± 0.0007 | 0.1640 ± 0.0055 | 0.4780 ± 0.0111 | 0.9821 ± 0.0004 |
| GraphSAGE (mean decoder) | GNN: player graph | base | 5 | 1.3259 ± 0.2204 | 1.3998 ± 0.2142 | 1.2893 ± 0.2248 | 1.3626 ± 0.2161 | 2.3248 ± 0.1191 | 2.3787 ± 0.0983 | 0.1305 ± 0.0198 | 0.1600 ± 0.0174 | 0.4499 ± 0.0573 | 0.9753 ± 0.0209 |
| R-GCN | GNN: player–set graph | base | 5 | 1.2127 ± 0.0031 | 1.2532 ± 0.0050 | 1.1693 ± 0.0029 | 1.2561 ± 0.0049 | 2.2763 ± 0.0030 | 2.3084 ± 0.0025 | 0.1223 ± 0.0002 | 0.1531 ± 0.0077 | **0.4874 ± 0.0074** | 0.9843 ± 0.0005 |
| GraphSAGE | GNN: player–set graph | base | 5 | 1.2161 ± 0.0083 | 1.2609 ± 0.0117 | 1.1731 ± 0.0074 | 1.2591 ± 0.0097 | 2.2789 ± 0.0079 | 2.3110 ± 0.0051 | 0.1222 ± 0.0007 | 0.1556 ± 0.0119 | 0.4736 ± 0.0080 | 0.9851 ± 0.0011 |
| GATv2 | GNN: player–set graph | base | 5 | 1.2218 ± 0.0024 | 1.2681 ± 0.0081 | 1.1813 ± 0.0050 | 1.2622 ± 0.0040 | 2.2844 ± 0.0037 | 2.3125 ± 0.0058 | 0.1222 ± 0.0007 | 0.1600 ± 0.0175 | 0.4578 ± 0.0100 | 0.9849 ± 0.0009 |
| R-GCN | GNN: player–set graph | + NTRP + weather | 5 | **1.2120 ± 0.0048** | **1.2436 ± 0.0052** | 1.1790 ± 0.0079 | **1.2449 ± 0.0118** | 2.2834 ± 0.0070 | **2.3038 ± 0.0050** | 0.1235 ± 0.0007 | 0.1733 ± 0.0111 | 0.4741 ± 0.0114 | 0.9834 ± 0.0008 |
| GraphSAGE | GNN: player–set graph | + NTRP + weather | 5 | 1.2224 ± 0.0038 | 1.2565 ± 0.0061 | 1.1938 ± 0.0056 | 1.2509 ± 0.0042 | 2.2980 ± 0.0067 | 2.3110 ± 0.0028 | 0.1246 ± 0.0007 | 0.1595 ± 0.0160 | 0.4588 ± 0.0131 | 0.9829 ± 0.0009 |
| GATv2 | GNN: player–set graph | + NTRP + weather | 5 | 1.2249 ± 0.0063 | 1.2692 ± 0.0115 | 1.1938 ± 0.0069 | 1.2560 ± 0.0065 | 2.2893 ± 0.0073 | 2.3138 ± 0.0075 | 0.1235 ± 0.0011 | 0.1630 ± 0.0088 | 0.4637 ± 0.0128 | 0.9821 ± 0.0004 |

**Findings.**

- Best: player–set R-GCN + NTRP + weather (test 1.212, validation 1.244). On test it ties with six other GNNs within 0.004 games (bootstrap 52–73%): player-graph GraphSAGE (1.2125), player–set R-GCN (1.2127), player-graph R-GCN sum / mean / concat (1.2136 / 1.2143 / 1.2161), player–set GraphSAGE (1.2161).
- Validation agrees: the same model is best there, beating the base player–set R-GCN in 96% of validation resamples and every other model in at least 99%.
- It beats multinomial logistic regression by 0.023 games in 87% of test resamples, and XGBoost in 100%. A constant forecast scores 1.765.
- By team A's error alone the player-graph R-GCN is first (1.168); by team B's alone, the best model (1.245).
- One player-graph GraphSAGE (mean decoder) seed diverged (± 0.22).
<!-- results:task2_class_summary:end -->
