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

Last run: 2026-11-09 00:28 · `python -m utcgnn xgboost` · outputs in `artifacts/xgboost`

- **Data:** 3,477 sets (2,394 train, 723 validation, 360 test), same splits and online protocol as `train`.
- **Features:** 35 per set from the 5 pre-session player features: per-team sum, min and max, plus the team A − team B difference of sums. Teams are swapped in training and predictions average both orientations.
- **Tuning:** randomized search, 60 candidates, 3-fold CV on training seasons only, grouped by session date. Best CV log loss 0.5269 ± 0.0102.
- **Selected hyperparameters:** `colsample_bytree=0.7639`, `gamma=1.986`, `learning_rate=0.01285`, `max_depth=4`, `min_child_weight=15.19`, `n_estimators=490`, `reg_lambda=1.598`, `subsample=0.8518`
- **Top features by gain:** `diff_sum_game_share`, `diff_sum_elo_scaled`, `diff_sum_smoothed_win_rate`, `diff_sum_log_games_per_set`, `team_b_min_log_sets`, `team_a_min_log_sets`, `team_a_sum_game_share`, `team_b_sum_log_sets`

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | 0.7178 | 0.8079 | 0.5284 | 0.7472 | 0.8310 | 0.5081 |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

Train: accuracy 0.7845, ROC-AUC 0.8684, log loss 0.4607. Validation cold-start sets (n=24): accuracy 0.6250, log loss 0.7978. The test season has 0 cold-start sets.

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`). All results are from a single seed and a single test season.
<!-- results:xgboost:end -->

<!-- results:train_concat:start -->
### GNN with concat decoder (`utcgnn/models.py`)

Last run: 2026-11-09 00:51 · `python -m utcgnn train --decoder concat` · outputs in `artifacts/main_concat`

- **Decoder:** team embedding = ReLU(Linear([z₁ ; z₂])) from 2d back to d (separate weights per partner slot). Both teams use the same decoder and the logit is score(A) − score(B).
- **Training:** 60 epochs, seed 42; selected epoch by validation log loss: R-GCN 32, GraphSAGE 55.

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **R-GCN (concat decoder)** | 0.7400 | 0.8218 | 0.5171 | 0.7556 | 0.8394 | 0.4986 |
| **GraphSAGE (concat decoder)** | 0.7400 | 0.8204 | 0.5168 | 0.7556 | 0.8450 | 0.4907 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |
| R-GCN (sum decoder, reference) | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE (sum decoder, reference) | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |

Baseline rows come from this same run. Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`). All results are from a single seed and a single test season.
<!-- results:train_concat:end -->

<!-- results:train_mean:start -->
### GNN with mean decoder (`utcgnn/models.py`)

Last run: 2026-11-09 22:08 · `python -m utcgnn train --decoder mean` · outputs in `artifacts/main_mean`

- **Decoder:** team embedding = ReLU(Linear((z₁ + z₂) / 2)), d to d (average pooling; partner order cannot matter). Both teams use the same decoder and the logit is score(A) − score(B).
- **Training:** 60 epochs, seed 42; selected epoch by validation log loss: R-GCN 53, GraphSAGE 52.

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **R-GCN (mean decoder)** | 0.7358 | 0.8237 | 0.5142 | 0.7556 | 0.8390 | 0.4982 |
| **GraphSAGE (mean decoder)** | 0.7386 | 0.8171 | 0.5214 | 0.7417 | 0.8426 | 0.4916 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |
| R-GCN (sum decoder, reference) | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE (sum decoder, reference) | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |

Baseline rows come from this same run. Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`). All results are from a single seed and a single test season.
<!-- results:train_mean:end -->

<!-- results:hetero_rgcn:start -->
### Player–set R-GCN (`utcgnn/hetero_models.py`)

Last run: 2026-11-09 23:21 · `python -m utcgnn train-hetero` · cpu · 275 s · outputs in `artifacts/hetero_rgcn`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court. Target features: week_of_season, court.
- **Model:** 4 RGCNConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 35, 45, 35, 36, 31.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set R-GCN** | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7611 ± 0.0063 | 0.8389 ± 0.0018 | 0.4991 ± 0.0027 |
| Player–set GraphSAGE | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7606 ± 0.0054 | 0.8400 ± 0.0028 | 0.4966 ± 0.0033 |
| Player–set GATv2 | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7661 ± 0.0021 | 0.8402 ± 0.0020 | 0.4964 ± 0.0017 |

Other player–set GNN rows come from `artifacts/hetero_<model>/metrics.json` when available. Validation cold-start log loss (n=24): 0.7011 ± 0.0031.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_rgcn:end -->

<!-- results:hetero_sage:start -->
### Player–set GraphSAGE (`utcgnn/hetero_models.py`)

Last run: 2026-11-09 23:24 · `python -m utcgnn train-hetero` · cpu · 181 s · outputs in `artifacts/hetero_sage`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court. Target features: week_of_season, court.
- **Model:** 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 20, 36, 31, 34, 40.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GraphSAGE** | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7606 ± 0.0054 | 0.8400 ± 0.0028 | 0.4966 ± 0.0033 |
| Player–set R-GCN | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7611 ± 0.0063 | 0.8389 ± 0.0018 | 0.4991 ± 0.0027 |
| Player–set GATv2 | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7661 ± 0.0021 | 0.8402 ± 0.0020 | 0.4964 ± 0.0017 |

Other player–set GNN rows come from `artifacts/hetero_<model>/metrics.json` when available. Validation cold-start log loss (n=24): 0.7108 ± 0.0128.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_sage:end -->

<!-- results:hetero_gat:start -->
### Player–set GATv2 (`utcgnn/hetero_models.py`)

Last run: 2026-11-25 17:35 · `python -m utcgnn train-hetero --models gat` · cpu · 1388 s · outputs in `artifacts/hetero_gat`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court. Target features: week_of_season, court.
- **Model:** 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 48, 57, 38, 77, 84.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GATv2** | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7661 ± 0.0021 | 0.8402 ± 0.0020 | 0.4964 ± 0.0017 |
| Player–set R-GCN | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7611 ± 0.0063 | 0.8389 ± 0.0018 | 0.4991 ± 0.0027 |
| Player–set GraphSAGE | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7606 ± 0.0054 | 0.8400 ± 0.0028 | 0.4966 ± 0.0033 |

Other player–set GNN rows come from `artifacts/hetero_<model>/metrics.json` when available. Validation cold-start log loss (n=24): 0.7213 ± 0.0207.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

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
Task 2 command from `artifacts/score_baselines/metrics.json`, `artifacts/xgboost_score/metrics.json`, `artifacts/score_class_baselines/metrics.json`, `artifacts/hetero_rgcn_score/metrics.json`, `artifacts/hetero_sage_score/metrics.json`, `artifacts/hetero_gat_score/metrics.json`, `artifacts/hetero_rgcn_ntrp_weather_score/metrics.json`, `artifacts/hetero_sage_ntrp_weather_score/metrics.json`, `artifacts/hetero_gat_ntrp_weather_score/metrics.json`, `artifacts/hetero_rgcn_score_class/metrics.json`, `artifacts/hetero_sage_score_class/metrics.json`, `artifacts/hetero_gat_score_class/metrics.json`, `artifacts/hetero_rgcn_ntrp_weather_score_class/metrics.json`, `artifacts/hetero_sage_ntrp_weather_score_class/metrics.json`, `artifacts/hetero_gat_ntrp_weather_score_class/metrics.json`.

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant 0.5 | 1.6452 | 0.2065 | 0.9591 | — | 1.5764 | 0.1955 | 0.9422 | — |
| Logistic regression (binomial) | 1.2654 | 0.1521 | 0.9812 | 0.8600 | 1.1901 | 0.1397 | 0.9904 | 0.8386 |
| XGBoost | 1.2899 | 0.1556 | 0.9794 | 0.8396 | 1.2050 | 0.1426 | 0.9902 | 0.8452 |
| Logistic regression (multinomial) + NTRP + weather, 14-class | 1.2623 | 0.1502 | 0.9781 | 0.8629 | 1.1852 | 0.1377 | 0.9871 | 0.8497 |
| XGBoost + NTRP + weather, 14-class | 1.2636 | 0.1534 | 0.9793 | 0.8824 | 1.2011 | 0.1423 | 0.9878 | 0.8332 |
| Player–set R-GCN | 1.2340 ± 0.0011 | 0.1470 ± 0.0006 | 0.9763 ± 0.0006 | 0.8754 ± 0.0045 | 1.1813 ± 0.0052 | 0.1378 ± 0.0004 | 0.9833 ± 0.0010 | 0.8330 ± 0.0047 |
| Player–set GraphSAGE | 1.2344 ± 0.0044 | 0.1468 ± 0.0008 | 0.9757 ± 0.0011 | 0.8667 ± 0.0047 | 1.1879 ± 0.0026 | 0.1379 ± 0.0004 | 0.9828 ± 0.0011 | 0.8407 ± 0.0034 |
| Player–set GATv2 | 1.2412 ± 0.0034 | 0.1484 ± 0.0005 | 0.9780 ± 0.0006 | 0.8659 ± 0.0063 | 1.1905 ± 0.0046 | 0.1387 ± 0.0003 | 0.9862 ± 0.0010 | 0.8450 ± 0.0051 |
| Player–set R-GCN + NTRP + weather, 14-class | 1.2406 ± 0.0090 | 0.1455 ± 0.0008 | 0.9749 ± 0.0010 | 0.8568 ± 0.0101 | 1.2176 ± 0.0068 | 0.1392 ± 0.0008 | 0.9784 ± 0.0006 | 0.8373 ± 0.0041 |
| Player–set GraphSAGE + NTRP + weather, 14-class | 1.2455 ± 0.0030 | 0.1465 ± 0.0006 | 0.9744 ± 0.0015 | 0.8409 ± 0.0092 | 1.2383 ± 0.0092 | 0.1411 ± 0.0010 | 0.9772 ± 0.0016 | 0.8358 ± 0.0064 |
| Player–set GATv2 + NTRP + weather, 14-class | 1.2455 ± 0.0060 | 0.1466 ± 0.0006 | 0.9749 ± 0.0009 | 0.8381 ± 0.0107 | 1.2195 ± 0.0131 | 0.1398 ± 0.0011 | 0.9786 ± 0.0026 | 0.8380 ± 0.0073 |

Validation has 723 sets and test 360;
68 and 56 players are ranked.
<!-- results:score_summary:end -->

<!-- results:score_baselines:start -->
### Task 2 baselines: constant and logistic regression (`utcgnn/score.py`)

Last run: 2026-11-24 23:27 · `python -m utcgnn score-baselines` · outputs in `artifacts/score_baselines`

- **Target:** team A's share of games, a / (a + b); same splits, history-only features and online protocol as Task 1.
- **Logistic regression:** binomial on games won (each set gives y=1 with weight a and y=0 with weight b), no intercept, swapped-team augmentation, on the team A − team B sums of the 5 pre-session player features. Fit on training seasons only.
- **Constant 0.5:** every set split evenly. Its total-standings ρ shows how much attendance (and set length) alone explains; its per-set ρ is undefined.
- **Data:** 2,394 train, 723 validation, 360 test sets.

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant 0.5 | 1.6452 | 0.2065 | 0.9591 | — | 1.5764 | 0.1955 | 0.9422 | — |
| Logistic regression (binomial) | 1.2654 | 0.1521 | 0.9812 | 0.8600 | 1.1901 | 0.1397 | 0.9904 | 0.8386 |

Logistic regression RMSE (games): validation 1.5138, test 1.4355. Cold-start MAE (games): validation 1.6896 (n=24), test — (n=0).
<!-- results:score_baselines:end -->

<!-- results:score_xgboost:start -->
### Task 2 XGBoost (`utcgnn/xgboost_baseline.py`)

Last run: 2026-11-24 23:27 · `python -m utcgnn xgboost --task score` · outputs in `artifacts/xgboost_score`

- **Target:** team A's share of games. `XGBRegressor(objective='reg:logistic')` on the share, weighted by games in the set; same 35 team features as the Task 1 XGBoost. Teams are swapped in training and predictions average both orientations, so share(B) = 1 − share(A).
- **Tuning:** 60 random candidates from the Task 1 search space, 3-fold CV on training seasons only, grouped by session date, scored by MAE in games. Best CV MAE 1.3223 ± 0.0242 games.
- **Selected hyperparameters:** `n_estimators=303`, `max_depth=5`, `learning_rate=0.01331`, `subsample=0.6406`, `colsample_bytree=0.8899`, `min_child_weight=33.62`, `reg_lambda=0.105`, `gamma=1.284`
- **Top features by gain:** `diff_sum_game_share`, `diff_sum_elo_scaled`, `diff_sum_log_games_per_set`, `diff_sum_smoothed_win_rate`, `team_a_min_log_sets`, `team_b_sum_log_sets`, `team_b_min_log_sets`, `team_b_max_log_games_per_set`

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 1.2899 | 0.1556 | 0.9794 | 0.8396 | 1.2050 | 0.1426 | 0.9902 | 0.8452 |

Train MAE 1.1763 games. RMSE (games): validation 1.5226, test 1.4271. Single seed, single test season.
<!-- results:score_xgboost:end -->

<!-- results:score_hetero_rgcn:start -->
### Task 2 Player–set R-GCN (`utcgnn/hetero_models.py`)

Last run: 2026-11-24 23:32 · `python -m utcgnn train-hetero --task score` · cpu · 271 s · outputs in `artifacts/hetero_rgcn_score`

- **Graph and model:** the Task 1 player–set graph and 4 RGCNConv layers, hidden size 32, dropout 0.1, unchanged. sigmoid(f(h) − f(h̃)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games). Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs 85, 102, 83, 121, 74.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set R-GCN | 1.2340 ± 0.0011 | 0.1470 ± 0.0006 | 0.9763 ± 0.0006 | 0.8754 ± 0.0045 | 1.1813 ± 0.0052 | 0.1378 ± 0.0004 | 0.9833 ± 0.0010 | 0.8330 ± 0.0047 |

Validation cold-start MAE (n=24): 1.6615 ± 0.0262 games. Averaging the 5 seeds' predictions gives test MAE 1.1797 games, ρ total 0.9838, ρ per set 0.8342.
<!-- results:score_hetero_rgcn:end -->

<!-- results:score_hetero_sage:start -->
### Task 2 Player–set GraphSAGE (`utcgnn/hetero_models.py`)

Last run: 2026-11-24 23:35 · `python -m utcgnn train-hetero --task score` · cpu · 177 s · outputs in `artifacts/hetero_sage_score`

- **Graph and model:** the Task 1 player–set graph and 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1, unchanged. sigmoid(f(h) − f(h̃)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games). Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs 60, 48, 42, 59, 62.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GraphSAGE | 1.2344 ± 0.0044 | 0.1468 ± 0.0008 | 0.9757 ± 0.0011 | 0.8667 ± 0.0047 | 1.1879 ± 0.0026 | 0.1379 ± 0.0004 | 0.9828 ± 0.0011 | 0.8407 ± 0.0034 |

Validation cold-start MAE (n=24): 1.6562 ± 0.0222 games. Averaging the 5 seeds' predictions gives test MAE 1.1861 games, ρ total 0.9836, ρ per set 0.8428.
<!-- results:score_hetero_sage:end -->

<!-- results:score_hetero_gat:start -->
### Task 2 Player–set GATv2 (`utcgnn/hetero_models.py`)

Last run: 2026-11-25 17:57 · `python -m utcgnn train-hetero --models gat --task score` · cpu · 1347 s · outputs in `artifacts/hetero_gat_score`

- **Graph and model:** the Task 1 player–set graph and 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1, unchanged from Task 1. sigmoid(f(h) − f(h̃)) is read as team A's share of games, so share(B) = 1 − share(A).
- **Training:** BCE with the soft label share = a / (a + b), weighted by games in the set (binomial likelihood of the games). Full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation MAE in games. Seeds 42, 43, 44, 45, 46; selected epochs 67, 89, 56, 165, 49.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GATv2 | 1.2412 ± 0.0034 | 0.1484 ± 0.0005 | 0.9780 ± 0.0006 | 0.8659 ± 0.0063 | 1.1905 ± 0.0046 | 0.1387 ± 0.0003 | 0.9862 ± 0.0010 | 0.8450 ± 0.0051 |

Validation cold-start MAE (n=24): 1.6416 ± 0.0084 games. Averaging the 5 seeds' predictions gives test MAE 1.1892 games, ρ total 0.9857, ρ per set 0.8448.
<!-- results:score_hetero_gat:end -->

<!-- results:hetero_ntrp_weather_summary:start -->
### Task 1 summary: adding USTA NTRP and 8 AM weather to the player–set GNNs

Run: 2026-11-30 · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features` · cpu · outputs in `artifacts/hetero_<model>_ntrp_weather`

- **Player nodes (+2):** `usta_ntrp` from `data/player_usta_ratings.xlsx` (0 when missing) and `has_ntrp` (1/0). 83 of 113 registered players have a rating.
- **Past-set and target nodes (+3 each):** temperature, relative humidity and wind speed at 8 AM local time on that set's date, from `data/la_weather_hourly/` (Open-Meteo archive, `pull_weather.py`). Weather is on both set types, so a player's embedding can relate past results to the conditions they were played in.
- Everything else matches the base runs (`artifacts/hetero_<model>`): same splits, 5 seeds (42–46), architecture, hyperparameters and epoch selection by validation log loss. New features are standardized with training-season statistics only.

Mean over 5 seeds; Δ = with extras − base features. Lower log loss is better.

| Model | Features | Train log loss | Val accuracy | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | base | 0.4710 | 0.7383 | 0.5003 | 0.7611 | 0.8389 | 0.4991 |
| R-GCN | + NTRP + weather | 0.4478 | 0.7416 | 0.4992 | 0.7583 | 0.8411 | 0.4971 |
| | Δ | −0.0232 | +0.0033 | −0.0011 | −0.0028 | +0.0022 | −0.0020 |
| GraphSAGE | base | 0.4747 | 0.7364 | 0.4986 | 0.7606 | 0.8400 | 0.4966 |
| GraphSAGE | + NTRP + weather | 0.4494 | 0.7483 | 0.4986 | 0.7617 | 0.8376 | 0.5014 |
| | Δ | −0.0253 | +0.0119 | 0.0000 | +0.0011 | −0.0024 | +0.0048 |
| GATv2 | base | 0.4697 | 0.7364 | 0.4987 | 0.7661 | 0.8402 | 0.4964 |
| GATv2 | + NTRP + weather | 0.4618 | 0.7444 | 0.5029 | 0.7572 | 0.8395 | 0.4972 |
| | Δ | −0.0079 | +0.0080 | +0.0042 | −0.0089 | −0.0007 | +0.0008 |

Seed standard deviations are 0.001–0.008 for these metrics (see the per-model sections below).

Validation log loss for cold-start sets (at least one player with no history) and for established sets:

| Model | Cold start (n=24), base | Cold start, + extras | Established (n=699), base | Established, + extras |
| --- | ---: | ---: | ---: | ---: |
| R-GCN | 0.7011 | 0.6110 | 0.4934 | 0.4954 |
| GraphSAGE | 0.7108 | 0.6184 | 0.4913 | 0.4944 |
| GATv2 | 0.7213 | 0.6251 | 0.4911 | 0.4988 |

**Findings**

1. **No overall gain.** On the selection metric (validation log loss) the extras are a tie for R-GCN and GraphSAGE and slightly worse for GATv2. On test, log loss changes by −0.002 to +0.005 and accuracy by −0.009 to +0.001, within about one to two seed standard deviations. Validation accuracy rises by 0.3–1.2 points for every model, but log loss does not follow, so this is mostly sets near 0.5 moving across the threshold.
2. **Cold-start sets improve clearly.** Validation cold-start log loss falls by about 0.09 for all three models (0.70–0.72 → 0.61–0.63), far beyond the seed spread. That is where an outside skill rating should help: a new player's history features are flat defaults. The sample is small (24 sets), and the test season has no cold-start sets, so test cannot confirm it.
3. **Established sets get slightly worse.** Validation log loss rises by 0.002–0.008 for established sets, which cancels the cold-start gain overall.
4. **Training fit improves much more than validation.** Training log loss drops by 0.008–0.025, while validation barely moves. The extra columns add capacity that mostly fits the training seasons. The NTRP snapshot adds to this: most ratings are year-end 2025, so for 2023–2025 training sets they partly reflect results from after the set was played. For validation (2026 Jan–Jun) and test (2026 Jul–Dec) the snapshot predates the season, except for 3 players rated in March–June 2026.

**Caveats.** NTRP and weather are added together, so this run cannot say which source causes the cold-start gain or the established-set loss. The expectation is NTRP for the cold-start gain (weather carries no player information without history), but an NTRP-only versus weather-only ablation would be needed to confirm it.
<!-- results:hetero_ntrp_weather_summary:end -->

<!-- results:hetero_rgcn_ntrp_weather:start -->
### Player–set R-GCN + NTRP + weather (`utcgnn/hetero_models.py`)

Last run: 2026-11-30 14:04 · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features` · cpu · 275 s · outputs in `artifacts/hetero_rgcn_ntrp_weather`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am. Target features: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am.
- **Model:** 4 RGCNConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 50, 54, 51, 39, 48.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set R-GCN + NTRP + weather** | 0.7416 ± 0.0018 | 0.8349 ± 0.0023 | 0.4992 ± 0.0034 | 0.7583 ± 0.0081 | 0.8411 ± 0.0008 | 0.4971 ± 0.0011 |
| Player–set R-GCN (base features) | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7611 ± 0.0063 | 0.8389 ± 0.0018 | 0.4991 ± 0.0027 |
| Player–set GraphSAGE (base features) | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7606 ± 0.0054 | 0.8400 ± 0.0028 | 0.4966 ± 0.0033 |
| Player–set GATv2 (base features) | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7661 ± 0.0021 | 0.8402 ± 0.0020 | 0.4964 ± 0.0017 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.6110 ± 0.0337.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_rgcn_ntrp_weather:end -->

<!-- results:hetero_sage_ntrp_weather:start -->
### Player–set GraphSAGE + NTRP + weather (`utcgnn/hetero_models.py`)

Last run: 2026-11-30 14:07 · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features` · cpu · 180 s · outputs in `artifacts/hetero_sage_ntrp_weather`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am. Target features: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am.
- **Model:** 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 47, 36, 40, 36, 32.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GraphSAGE + NTRP + weather** | 0.7483 ± 0.0053 | 0.8352 ± 0.0013 | 0.4986 ± 0.0020 | 0.7617 ± 0.0067 | 0.8376 ± 0.0021 | 0.5014 ± 0.0030 |
| Player–set R-GCN + NTRP + weather | 0.7416 ± 0.0018 | 0.8349 ± 0.0023 | 0.4992 ± 0.0034 | 0.7583 ± 0.0081 | 0.8411 ± 0.0008 | 0.4971 ± 0.0011 |
| Player–set R-GCN (base features) | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7611 ± 0.0063 | 0.8389 ± 0.0018 | 0.4991 ± 0.0027 |
| Player–set GraphSAGE (base features) | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7606 ± 0.0054 | 0.8400 ± 0.0028 | 0.4966 ± 0.0033 |
| Player–set GATv2 (base features) | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7661 ± 0.0021 | 0.8402 ± 0.0020 | 0.4964 ± 0.0017 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.6184 ± 0.0283.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_sage_ntrp_weather:end -->

<!-- results:hetero_gat_ntrp_weather:start -->
### Player–set GATv2 + NTRP + weather (`utcgnn/hetero_models.py`)

Last run: 2026-11-30 14:30 · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features` · cpu · 1392 s · outputs in `artifacts/hetero_gat_ntrp_weather`

- **Graph:** one PyG graph per match date with player, past-set and target nodes. Past sets are linked to players by won/lost edges; targets receive side A/B edges and carry no result. Player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp. Past-set features: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am. Target features: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am.
- **Model:** 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1; swap readout f(h) − f(h̃), so P(A wins) = 1 − P(B wins).
- **Training:** full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation log loss. Seeds 42, 43, 44, 45, 46; selected epochs 37, 60, 46, 48, 63.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds:

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Player–set GATv2 + NTRP + weather** | 0.7444 ± 0.0033 | 0.8315 ± 0.0033 | 0.5029 ± 0.0033 | 0.7572 ± 0.0069 | 0.8395 ± 0.0014 | 0.4972 ± 0.0024 |
| Player–set R-GCN + NTRP + weather | 0.7416 ± 0.0018 | 0.8349 ± 0.0023 | 0.4992 ± 0.0034 | 0.7583 ± 0.0081 | 0.8411 ± 0.0008 | 0.4971 ± 0.0011 |
| Player–set GraphSAGE + NTRP + weather | 0.7483 ± 0.0053 | 0.8352 ± 0.0013 | 0.4986 ± 0.0020 | 0.7617 ± 0.0067 | 0.8376 ± 0.0021 | 0.5014 ± 0.0030 |
| Player–set R-GCN (base features) | 0.7383 ± 0.0022 | 0.8333 ± 0.0011 | 0.5003 ± 0.0017 | 0.7611 ± 0.0063 | 0.8389 ± 0.0018 | 0.4991 ± 0.0027 |
| Player–set GraphSAGE (base features) | 0.7364 ± 0.0050 | 0.8336 ± 0.0015 | 0.4986 ± 0.0024 | 0.7606 ± 0.0054 | 0.8400 ± 0.0028 | 0.4966 ± 0.0033 |
| Player–set GATv2 (base features) | 0.7364 ± 0.0033 | 0.8336 ± 0.0010 | 0.4987 ± 0.0008 | 0.7661 ± 0.0021 | 0.8402 ± 0.0020 | 0.4964 ± 0.0017 |

Other player–set GNN rows come from `artifacts/hetero_<model>[_<extra features>]/metrics.json` when available. Validation cold-start log loss (n=24): 0.6251 ± 0.0166.

Reference models (single seed):

| Model | Val accuracy | Val ROC-AUC | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 0.7358 | 0.8236 | 0.5154 | 0.7417 | 0.8376 | 0.4988 |
| GraphSAGE | 0.7441 | 0.8225 | 0.5147 | 0.7667 | 0.8447 | 0.4892 |
| Elo | 0.7234 | 0.8034 | 0.5427 | 0.7278 | 0.8257 | 0.5186 |
| Tabular logistic | 0.7261 | 0.8167 | 0.5193 | 0.7417 | 0.8348 | 0.5013 |
| Cumulative games won | 0.4772 | 0.4564 | 0.7134 | 0.4944 | 0.4864 | 0.7087 |

Reference rows are copied from `reports/metrics.json` (seed 42 run of `python -m utcgnn train`).
<!-- results:hetero_gat_ntrp_weather:end -->

<!-- results:score_class_summary:start -->
### Task 2 as 14-class classification: summary

Run: 2026-11-30 · `python -m utcgnn train-hetero --models rgcn sage gat --extra-features --task score-class` · cpu · outputs in `artifacts/hetero_<model>_ntrp_weather_score_class`

- **Target:** which team wins and with which set score, giving 14 classes (A or B × 6-0, 6-1, 6-2, 6-3, 6-4, 7-5, 7-6). Every one of the 3,477 sets used fits one of them.
- **Model:** the player–set graph with NTRP and 8 AM weather features, as in the Task 1 extra-features runs. The readout g gives A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), then a softmax over 14, so swapping the teams mirrors every class. Cross-entropy, epoch chosen by validation class log loss, 5 seeds (42–46), other settings as before.

Mean over 5 seeds (seed standard deviations in the per-model sections below):

| Model | Val class log loss | Test class log loss | Val exact score | Test exact score | Val within one game | Test within one game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training class frequencies | 2.5765 | 2.5631 | ≈0.10 | ≈0.10 | — | — |
| R-GCN | **2.3038** | **2.2727** | **0.1972** | **0.1778** | **0.4622** | **0.4767** |
| GraphSAGE | 2.3110 | 2.2903 | 0.1859 | 0.1639 | 0.4620 | 0.4589 |
| GATv2 | 2.3138 | 2.2823 | 0.1801 | 0.1700 | 0.4562 | 0.4650 |
| Logistic regression (multinomial) | 2.3462 | 2.2902 | 0.1743 | **0.1806** | 0.4537 | 0.4722 |
| XGBoost | 2.3532 | 2.3087 | 0.1701 | 0.1750 | 0.4412 | 0.4528 |

GNN rows are means over 5 seeds; the logistic and XGBoost rows are single runs (`python -m utcgnn score-class-baselines`, same features, `artifacts/score_class_baselines`). The frequency row predicts the same distribution for every set; its exact-score accuracy is the most common class's share (about 10% in each split). Uniform guessing gives log loss ln 14 = 2.639.

**Secondary metric: ranked probability score (RPS).** The 14 classes are ordered from team A's best to worst result by A's share of games (A 6-0, A 6-1, …, A 7-6, B 7-6, …, B 6-0), and RPS compares the predicted and actual cumulative distributions along that order. It is 0 for a perfect forecast and 1 for all probability on the opposite extreme; predicting a neighbouring score costs 1/13, so near misses count as nearly right. Lower is better.

| Model | Val RPS | Test RPS |
| --- | ---: | ---: |
| Training class frequencies | 0.1752 | 0.1699 |
| R-GCN | **0.1252 ± 0.0009** | 0.1220 ± 0.0007 |
| GraphSAGE | 0.1260 ± 0.0003 | 0.1233 ± 0.0006 |
| GATv2 | 0.1266 ± 0.0007 | 0.1224 ± 0.0009 |
| Logistic regression (multinomial) | 0.1290 | **0.1214** |
| XGBoost | 0.1308 | 0.1241 |

**Player points over the season.** A player's points in a set are the games their team won. Every week of a split is predicted from the results before it (weights fixed), each player's predicted points are summed over the sets they played, and Spearman ρ compares predicted with actual season points. Expected points weight each class's games by its probability; most-likely-score points use only the top class. Neither uses the actual number of games in a set. The test season has 63 players (56 with 5+ sets); validation has 73 (68).

| Model | Val ρ, expected | Test ρ, expected | Test ρ, most likely score | Test ρ, 5+ sets |
| --- | ---: | ---: | ---: | ---: |
| Sets played only (attendance) | 0.9635 | 0.9471 | — | 0.9254 |
| R-GCN | 0.9837 ± 0.0004 | 0.9869 ± 0.0007 | **0.9803 ± 0.0011** | 0.9816 ± 0.0011 |
| GraphSAGE | 0.9829 ± 0.0009 | 0.9869 ± 0.0013 | 0.9771 ± 0.0026 | 0.9815 ± 0.0018 |
| GATv2 | 0.9819 ± 0.0008 | 0.9872 ± 0.0010 | 0.9777 ± 0.0035 | 0.9819 ± 0.0015 |
| Logistic regression (multinomial) | 0.9835 | **0.9892** | 0.9754 | **0.9850** |
| XGBoost | **0.9858** | 0.9884 | 0.9758 | 0.9839 |

Per-player tables (sets, actual points, expected points, most-likely-score points, actual and predicted rank) are in `test_points.csv` in each GNN's output folder and in `artifacts/score_class_baselines/<model>/`.

Who wins, from P(A wins) = the sum of the 7 A-wins probabilities, compared with the Task 1 models trained on the same features:

| Model | Val accuracy | Val log loss | Test accuracy | Test ROC-AUC | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| R-GCN, 14-class | 0.7411 | 0.4986 | 0.7617 | 0.8428 | 0.4966 |
| R-GCN, Task 1 (+ NTRP + weather) | 0.7416 | 0.4992 | 0.7583 | 0.8411 | 0.4971 |
| GraphSAGE, 14-class | 0.7433 | 0.5021 | 0.7578 | 0.8410 | 0.4994 |
| GraphSAGE, Task 1 (+ NTRP + weather) | 0.7483 | 0.4986 | 0.7617 | 0.8376 | 0.5014 |
| GATv2, 14-class | 0.7405 | 0.5060 | 0.7544 | 0.8413 | 0.4955 |
| GATv2, Task 1 (+ NTRP + weather) | 0.7444 | 0.5029 | 0.7572 | 0.8395 | 0.4972 |
| Logistic regression, 14-class | 0.7372 | 0.5149 | 0.7333 | 0.8352 | 0.5006 |
| XGBoost, 14-class | 0.7427 | 0.5255 | 0.7361 | 0.8293 | 0.5196 |

Expected game share Σ P × a / (a + b), against the binomial Task 2 models (base features; full table in the Task 2 summary above):

| Model | Val MAE (games) | Test MAE (games) | Val ρ per set | Test ρ per set |
| --- | ---: | ---: | ---: | ---: |
| R-GCN, binomial | 1.2340 | 1.1813 | 0.8754 | 0.8330 |
| R-GCN, 14-class | 1.2406 | 1.2176 | 0.8568 | 0.8373 |
| GraphSAGE, binomial | 1.2344 | 1.1879 | 0.8667 | 0.8407 |
| GraphSAGE, 14-class | 1.2455 | 1.2383 | 0.8409 | 0.8358 |
| GATv2, binomial | 1.2412 | 1.1905 | 0.8659 | 0.8450 |
| GATv2, 14-class | 1.2455 | 1.2195 | 0.8381 | 0.8380 |
| Logistic regression, 14-class | 1.2623 | 1.1852 | 0.8629 | 0.8497 |
| XGBoost, 14-class | 1.2636 | 1.2011 | 0.8824 | 0.8332 |

**Findings**

1. **The exact score is hard to predict, but the models learn real structure.** Class log loss falls from 2.58 (training frequencies) to 2.27–2.31, and the most likely score is exactly right 16–20% of the time, about twice the 10% from always predicting the most common class. It has the right winner and is within one game for each team in 46–48% of sets. R-GCN is best on every class metric in both splits.
2. **Who wins comes out as well as from Task 1.** Summing the A-wins classes gives win log loss and ROC-AUC within about ±0.004 of the Task 1 models on the same features, so the 14-class model also does the Task 1 job, with no loss.
3. **Expected game share is slightly worse than the binomial models.** Test MAE is 0.03–0.05 games higher, and validation per-set ρ is 0.01–0.03 lower. Two differences make this comparison imperfect: the binomial models use the base features, and they are trained on exactly this quantity (games-weighted likelihood of the share). The 14-class loss spreads effort over the whole score distribution, not only the expected share.
4. **The GNNs beat the non-graph baselines on the classification itself, but not on every derived metric.** With the same features, R-GCN's class log loss is 0.04–0.05 lower than logistic regression and XGBoost on validation and 0.02–0.04 lower on test, and its win log loss is 0.016–0.027 lower on validation. Exact-score and within-one accuracy are close (the logistic model is marginally best on test exact score, 18.1% vs 17.8%). On expected game share the picture is mixed: the logistic model has the lowest test MAE of the 14-class models (1.185 games, near the binomial R-GCN's 1.181) and XGBoost the highest validation per-set ρ (0.882), while the GNNs have lower validation MAE (1.241 vs 1.262). The baselines are single runs on one test season, so differences of about 0.01 are within noise.
5. **XGBoost overfits the score classes.** Its training exact-score accuracy is 35% against 17% on validation and test, and the tuned model is heavily regularized (`min_child_weight` ≈ 34, learning rate 0.013) yet still has the worst held-out class and win log loss. Its top features by gain are the A − B differences of game share, Elo, games per set and win rate, then each team's maximum NTRP and the court.
6. **RPS agrees with log loss on validation, and is a near-tie on test.** Every model roughly halves the distance from the class-frequency baseline (0.175 → 0.125–0.131 on validation). R-GCN has the lowest validation RPS; on test, logistic regression (0.1214) edges R-GCN (0.1220), within one seed standard deviation.
7. **Season points are ranked almost perfectly, but mostly because of attendance.** Expected points give test ρ ≈ 0.987–0.989 for every model, against 0.947 for ranking by sets played alone: who plays more sets scores more points. The models add about 0.04 of ρ (0.06 for players with 5+ sets), and all five are within about 0.003 of each other, so this metric cannot separate them. Expected points beat most-likely-score points for every model (0.987 vs 0.975–0.980 on test), because the top class discards the uncertainty in each set. To compare models on skill rather than attendance, the per-set ρ in the Task 2 table above (expected vs actual share of games, 0.83–0.85 on test) is more informative.
8. **Cold-start sets:** validation class log loss for the 24 cold-start sets is 2.34–2.39, close to the overall 2.30–2.31, consistent with NTRP helping new players as in Task 1. The baselines do worse there (logistic 2.50, XGBoost 2.42). The test season has no cold-start sets.

**Caveats.** The binomial Task 2 models have not been rerun with NTRP and weather (`--task score --extra-features`), so the share comparison mixes the change of formulation with the change of features. The score classes are treated as unordered; an ordinal loss could use the fact that 6-4 is closer to 6-3 than to 6-0.
<!-- results:score_class_summary:end -->

<!-- results:score_class_hetero_rgcn_ntrp_weather:start -->
### Task 2 (14 classes) Player–set R-GCN + NTRP + weather (`utcgnn/score_class.py`)

Last run: 2026-11-30 23:08 · `python -m utcgnn train-hetero --task score-class --extra-features --models rgcn sage gat` · cpu · 274 s · outputs in `artifacts/hetero_rgcn_ntrp_weather_score_class`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6.
- **Graph and model:** the Task 1 player–set graph (player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp; past-set: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am; target: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am) and 4 RGCNConv layers, hidden size 32, dropout 0.1. Readout g: A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), softmax over 14, so swapping the teams maps each class to its mirror.
- **Training:** 14-class cross-entropy, full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation class log loss. Seeds 42, 43, 44, 45, 46; selected epochs 61, 60, 47, 60, 52.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds. Win metrics use P(A wins) = the sum of the 7 A-wins probabilities. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games. Points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split), each date predicted from the results before it.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.2343 ± 0.0067 | 2.3038 ± 0.0050 | 2.2727 ± 0.0071 |
| RPS (secondary) | 0.1195 ± 0.0006 | 0.1252 ± 0.0009 | 0.1220 ± 0.0007 |
| Exact score accuracy | 0.2047 ± 0.0062 | 0.1972 ± 0.0111 | 0.1778 ± 0.0136 |
| Within one game | 0.4744 ± 0.0052 | 0.4622 ± 0.0104 | 0.4767 ± 0.0131 |
| Win accuracy | 0.7909 ± 0.0031 | 0.7411 ± 0.0033 | 0.7617 ± 0.0097 |
| Win ROC-AUC | 0.8698 ± 0.0015 | 0.8353 ± 0.0036 | 0.8428 ± 0.0029 |
| Win log loss | 0.4517 ± 0.0022 | 0.4986 ± 0.0048 | 0.4966 ± 0.0031 |
| |E[A games] − A games| | 1.2173 ± 0.0039 | 1.2792 ± 0.0061 | 1.1704 ± 0.0066 |
| Points ρ, all players (expected points) | 0.9983 ± 0.0001 | 0.9837 ± 0.0004 | 0.9869 ± 0.0007 |
| Points ρ, all players (most likely score) | 0.9955 ± 0.0004 | 0.9706 ± 0.0025 | 0.9803 ± 0.0011 |
| Points ρ, players with 5+ sets (expected points) | 0.9980 ± 0.0001 | 0.9800 ± 0.0005 | 0.9816 ± 0.0011 |

Ranking players by sets played alone gives points ρ 0.9471 over all 63 players and 0.9254 over the 56 with 5+ sets (test). Seed-averaged model, test points ρ: 0.9866 (expected), 0.9821 (most likely score); per-player table in `artifacts/hetero_rgcn_ntrp_weather_score_class/test_points.csv`.

Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5631 (test). Validation cold-start class log loss (n=24): 2.3859 ± 0.0177.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set R-GCN + NTRP + weather, 14-class | 1.2406 ± 0.0090 | 0.1455 ± 0.0008 | 0.9749 ± 0.0010 | 0.8568 ± 0.0101 | 1.2176 ± 0.0068 | 0.1392 ± 0.0008 | 0.9784 ± 0.0006 | 0.8373 ± 0.0041 |
<!-- results:score_class_hetero_rgcn_ntrp_weather:end -->

<!-- results:score_class_hetero_sage_ntrp_weather:start -->
### Task 2 (14 classes) Player–set GraphSAGE + NTRP + weather (`utcgnn/score_class.py`)

Last run: 2026-11-30 23:11 · `python -m utcgnn train-hetero --task score-class --extra-features --models rgcn sage gat` · cpu · 180 s · outputs in `artifacts/hetero_sage_ntrp_weather_score_class`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6.
- **Graph and model:** the Task 1 player–set graph (player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp; past-set: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am; target: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am) and 4 per-edge-type SAGEConv layers, hidden size 32, dropout 0.1. Readout g: A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), softmax over 14, so swapping the teams maps each class to its mirror.
- **Training:** 14-class cross-entropy, full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation class log loss. Seeds 42, 43, 44, 45, 46; selected epochs 45, 51, 50, 39, 40.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds. Win metrics use P(A wins) = the sum of the 7 A-wins probabilities. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games. Points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split), each date predicted from the results before it.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.2486 ± 0.0091 | 2.3110 ± 0.0028 | 2.2903 ± 0.0057 |
| RPS (secondary) | 0.1211 ± 0.0012 | 0.1260 ± 0.0003 | 0.1233 ± 0.0006 |
| Exact score accuracy | 0.2019 ± 0.0047 | 0.1859 ± 0.0104 | 0.1639 ± 0.0161 |
| Within one game | 0.4680 ± 0.0071 | 0.4620 ± 0.0076 | 0.4589 ± 0.0138 |
| Win accuracy | 0.7829 ± 0.0023 | 0.7433 ± 0.0017 | 0.7578 ± 0.0071 |
| Win ROC-AUC | 0.8655 ± 0.0034 | 0.8320 ± 0.0021 | 0.8410 ± 0.0013 |
| Win log loss | 0.4581 ± 0.0049 | 0.5021 ± 0.0020 | 0.4994 ± 0.0020 |
| |E[A games] − A games| | 1.2391 ± 0.0125 | 1.2906 ± 0.0076 | 1.1836 ± 0.0052 |
| Points ρ, all players (expected points) | 0.9979 ± 0.0001 | 0.9829 ± 0.0009 | 0.9869 ± 0.0013 |
| Points ρ, all players (most likely score) | 0.9946 ± 0.0005 | 0.9659 ± 0.0039 | 0.9771 ± 0.0026 |
| Points ρ, players with 5+ sets (expected points) | 0.9976 ± 0.0002 | 0.9790 ± 0.0012 | 0.9815 ± 0.0018 |

Ranking players by sets played alone gives points ρ 0.9471 over all 63 players and 0.9254 over the 56 with 5+ sets (test). Seed-averaged model, test points ρ: 0.9873 (expected), 0.9777 (most likely score); per-player table in `artifacts/hetero_sage_ntrp_weather_score_class/test_points.csv`.

Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5631 (test). Validation cold-start class log loss (n=24): 2.3689 ± 0.0453.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GraphSAGE + NTRP + weather, 14-class | 1.2455 ± 0.0030 | 0.1465 ± 0.0006 | 0.9744 ± 0.0015 | 0.8409 ± 0.0092 | 1.2383 ± 0.0092 | 0.1411 ± 0.0010 | 0.9772 ± 0.0016 | 0.8358 ± 0.0064 |
<!-- results:score_class_hetero_sage_ntrp_weather:end -->

<!-- results:score_class_hetero_gat_ntrp_weather:start -->
### Task 2 (14 classes) Player–set GATv2 + NTRP + weather (`utcgnn/score_class.py`)

Last run: 2026-11-30 23:35 · `python -m utcgnn train-hetero --task score-class --extra-features --models rgcn sage gat` · cpu · 1440 s · outputs in `artifacts/hetero_gat_ntrp_weather_score_class`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6.
- **Graph and model:** the Task 1 player–set graph (player features: log_sets, smoothed_win_rate, game_share, elo_scaled, log_games_per_set, usta_ntrp, has_ntrp; past-set: winner_games, loser_games, weeks_before, week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am; target: week_of_season, court, temperature_2m_8am, relative_humidity_2m_8am, wind_speed_10m_8am) and 4 per-edge-type GATv2Conv layers (4 attention heads averaged, a separate attention per edge type, a learned self term per node type, no attention dropout), hidden size 32, dropout 0.1. Readout g: A-wins logits g([h, h̃]) and B-wins logits g([h̃, h]), softmax over 14, so swapping the teams maps each class to its mirror.
- **Training:** 14-class cross-entropy, full batch, Adam (learning rate 0.005, weight decay 0.001), up to 200 epochs, epoch chosen by validation class log loss. Seeds 42, 43, 44, 45, 46; selected epochs 62, 67, 66, 51, 60.
- **Data:** 2,394 train, 723 validation, 360 test sets.

Mean ± standard deviation over 5 seeds. Win metrics use P(A wins) = the sum of the 7 A-wins probabilities. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games. Points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split), each date predicted from the results before it.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.2857 ± 0.0163 | 2.3138 ± 0.0075 | 2.2823 ± 0.0072 |
| RPS (secondary) | 0.1250 ± 0.0021 | 0.1266 ± 0.0007 | 0.1224 ± 0.0009 |
| Exact score accuracy | 0.1860 ± 0.0036 | 0.1801 ± 0.0097 | 0.1700 ± 0.0109 |
| Within one game | 0.4584 ± 0.0051 | 0.4562 ± 0.0082 | 0.4650 ± 0.0150 |
| Win accuracy | 0.7711 ± 0.0053 | 0.7405 ± 0.0019 | 0.7544 ± 0.0042 |
| Win ROC-AUC | 0.8538 ± 0.0064 | 0.8273 ± 0.0019 | 0.8413 ± 0.0017 |
| Win log loss | 0.4757 ± 0.0093 | 0.5060 ± 0.0025 | 0.4955 ± 0.0030 |
| |E[A games] − A games| | 1.2765 ± 0.0247 | 1.3076 ± 0.0111 | 1.1847 ± 0.0079 |
| Points ρ, all players (expected points) | 0.9974 ± 0.0004 | 0.9819 ± 0.0008 | 0.9872 ± 0.0010 |
| Points ρ, all players (most likely score) | 0.9946 ± 0.0011 | 0.9678 ± 0.0041 | 0.9777 ± 0.0035 |
| Points ρ, players with 5+ sets (expected points) | 0.9970 ± 0.0005 | 0.9778 ± 0.0010 | 0.9819 ± 0.0015 |

Ranking players by sets played alone gives points ρ 0.9471 over all 63 players and 0.9254 over the 56 with 5+ sets (test). Seed-averaged model, test points ρ: 0.9880 (expected), 0.9797 (most likely score); per-player table in `artifacts/hetero_gat_ntrp_weather_score_class/test_points.csv`.

Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5631 (test). Validation cold-start class log loss (n=24): 2.3425 ± 0.0121.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Player–set GATv2 + NTRP + weather, 14-class | 1.2455 ± 0.0060 | 0.1466 ± 0.0006 | 0.9749 ± 0.0009 | 0.8381 ± 0.0107 | 1.2195 ± 0.0131 | 0.1398 ± 0.0011 | 0.9786 ± 0.0026 | 0.8380 ± 0.0073 |
<!-- results:score_class_hetero_gat_ntrp_weather:end -->

<!-- results:score_class_baselines:start -->
### Task 2 (14 classes) baselines: multinomial logistic regression and XGBoost (`utcgnn/score_class_baselines.py`)

Last run: 2026-11-30 23:36 · `python -m utcgnn score-class-baselines` · outputs in `artifacts/score_class_baselines`

- **Target:** one of 14 classes, team A or team B winning with 6-0, 6-1, 6-2, 6-3, 6-4, 7-5 or 7-6, as for the 14-class GNNs.
- **Features:** 7 per player (the 5 pre-session history features, `usta_ntrp`, `has_ntrp`) and 5 per set (week of season, court, 8 AM temperature, humidity and wind). XGBoost: per-team sum, min and max, the A − B difference of sums and the set features (54 columns). Logistic regression: standardized A − B sums, A + B sums and the set features (19 columns).
- **Symmetry:** trained on every set as listed and with the teams swapped (labels mirrored); predictions average both orientations, so swapping the teams mirrors every class exactly.
- **Tuning (training seasons only, 3-fold CV grouped by session date, log loss):** logistic C = 0.1 (CV log loss 2.3913); XGBoost 60 random candidates from the Task 1 search space, best CV log loss 2.3966 ± 0.0110, selected `colsample_bytree=0.8899`, `gamma=1.284`, `learning_rate=0.01331`, `max_depth=5`, `min_child_weight=33.62`, `n_estimators=303`, `reg_lambda=0.105`, `subsample=0.6406`.
- **Top XGBoost features by gain:** `diff_sum_game_share`, `diff_sum_elo_scaled`, `diff_sum_log_games_per_set`, `diff_sum_smoothed_win_rate`, `team_a_max_usta_ntrp`, `team_b_max_usta_ntrp`, `team_b_sum_log_games_per_set`, `court`

Multinomial logistic regression (single run):

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.3302 ± 0.0000 | 2.3462 ± 0.0000 | 2.2902 ± 0.0000 |
| RPS (secondary) | 0.1347 ± 0.0000 | 0.1290 ± 0.0000 | 0.1214 ± 0.0000 |
| Exact score accuracy | 0.1901 ± 0.0000 | 0.1743 ± 0.0000 | 0.1806 ± 0.0000 |
| Within one game | 0.4336 ± 0.0000 | 0.4537 ± 0.0000 | 0.4722 ± 0.0000 |
| Win accuracy | 0.7381 ± 0.0000 | 0.7372 ± 0.0000 | 0.7333 ± 0.0000 |
| Win ROC-AUC | 0.8185 ± 0.0000 | 0.8207 ± 0.0000 | 0.8352 ± 0.0000 |
| Win log loss | 0.5209 ± 0.0000 | 0.5149 ± 0.0000 | 0.5006 ± 0.0000 |
| |E[A games] − A games| | 1.3798 ± 0.0000 | 1.3537 ± 0.0000 | 1.2022 ± 0.0000 |
| Points ρ, all players (expected points) | 0.9959 ± 0.0000 | 0.9835 ± 0.0000 | 0.9892 ± 0.0000 |
| Points ρ, all players (most likely score) | 0.9931 ± 0.0000 | 0.9665 ± 0.0000 | 0.9754 ± 0.0000 |
| Points ρ, players with 5+ sets (expected points) | 0.9953 ± 0.0000 | 0.9797 ± 0.0000 | 0.9850 ± 0.0000 |

XGBoost (single run):

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Class log loss | 2.1387 ± 0.0000 | 2.3532 ± 0.0000 | 2.3087 ± 0.0000 |
| RPS (secondary) | 0.1299 ± 0.0000 | 0.1308 ± 0.0000 | 0.1241 ± 0.0000 |
| Exact score accuracy | 0.3500 ± 0.0000 | 0.1701 ± 0.0000 | 0.1750 ± 0.0000 |
| Within one game | 0.4975 ± 0.0000 | 0.4412 ± 0.0000 | 0.4528 ± 0.0000 |
| Win accuracy | 0.7494 ± 0.0000 | 0.7427 ± 0.0000 | 0.7361 ± 0.0000 |
| Win ROC-AUC | 0.8355 ± 0.0000 | 0.8236 ± 0.0000 | 0.8293 ± 0.0000 |
| Win log loss | 0.5129 ± 0.0000 | 0.5255 ± 0.0000 | 0.5196 ± 0.0000 |
| |E[A games] − A games| | 1.3962 ± 0.0000 | 1.4250 ± 0.0000 | 1.2836 ± 0.0000 |
| Points ρ, all players (expected points) | 0.9956 ± 0.0000 | 0.9858 ± 0.0000 | 0.9884 ± 0.0000 |
| Points ρ, all players (most likely score) | 0.9936 ± 0.0000 | 0.9623 ± 0.0000 | 0.9758 ± 0.0000 |
| Points ρ, players with 5+ sets (expected points) | 0.9949 ± 0.0000 | 0.9824 ± 0.0000 | 0.9839 ± 0.0000 |

The ± values are 0: these are single deterministic runs. RPS orders the classes from A 6-0 to B 6-0 by team A's share of games; points ρ is Spearman between each player's predicted and actual points (games won by their team, summed over their sets in the split). Ranking players by sets played alone gives points ρ 0.9471 over all 63 players and 0.9254 over the 56 with 5+ sets (test); per-player tables in `artifacts/score_class_baselines/<model>/test_points.csv`. Predicting the training-season class frequencies for every set gives class log loss 2.5864 (train), 2.5765 (validation), 2.5631 (test). Validation cold-start class log loss (n=24): logistic 2.5049, XGBoost 2.4204.

Expected game share (Σ P × a / (a + b)), scored as the binomial Task 2 models:

| Model | Val MAE (games) | Val MAE (share) | Val ρ total | Val ρ per set | Test MAE (games) | Test MAE (share) | Test ρ total | Test ρ per set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (multinomial) + NTRP + weather, 14-class | 1.2623 | 0.1502 | 0.9781 | 0.8629 | 1.1852 | 0.1377 | 0.9871 | 0.8497 |
| XGBoost + NTRP + weather, 14-class | 1.2636 | 0.1534 | 0.9793 | 0.8824 | 1.2011 | 0.1423 | 0.9878 | 0.8332 |
<!-- results:score_class_baselines:end -->
