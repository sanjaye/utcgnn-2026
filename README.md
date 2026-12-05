# UTC temporal doubles graph

Python implementation of the supplied **Player Strength and Doubles Outcome
Prediction in a Tennis Ladder Using Graph Neural Networks** project proposal.
This is a project proposal, not an experimental result or a complete published
architecture specification. The implementation makes the choices below explicit.

## Run

Python 3.12, CPU. In this environment the interpreter is
`/workspace/utcgnn-venv/bin/python`. To reproduce elsewhere:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On macOS, install `torch==2.9.1` without the `+cpu` suffix (that suffix only exists
for Linux and Windows wheels). `xgboost` needs an OpenMP runtime there; torch ships
one and is imported first, so no separate `brew install libomp` is needed.

Put the two inputs under `data/` (already done locally). From the repository:

```bash
/workspace/utcgnn-venv/bin/python -m utcgnn profile --export-graph artifacts/graph
/workspace/utcgnn-venv/bin/python -m unittest discover -s tests -v
/workspace/utcgnn-venv/bin/python -m utcgnn train --epochs 60
# Optional: additional expanding-window tests, starting with three seasons.
/workspace/utcgnn-venv/bin/python -m utcgnn train --epochs 60 --rolling --output artifacts/rolling
# Concatenation team decoder instead of summing partners (writes artifacts/main_concat).
/workspace/utcgnn-venv/bin/python -m utcgnn train --decoder concat
# Average-pooling team decoder with a ReLU layer (writes artifacts/main_mean).
/workspace/utcgnn-venv/bin/python -m utcgnn train --decoder mean
# Proposal's player–set graph in PyTorch Geometric (R-GCN and GraphSAGE, 5 seeds);
# runs on a GPU when available. Colab steps are in reports/experiments.md.
/workspace/utcgnn-venv/bin/python -m utcgnn train-hetero
# XGBoost baseline on the same features and splits; see reports/experiments.md.
/workspace/utcgnn-venv/bin/python -m utcgnn xgboost
# Task 2 (team A's share of games): baselines, XGBoost and the player–set GNNs.
/workspace/utcgnn-venv/bin/python -m utcgnn score-baselines
/workspace/utcgnn-venv/bin/python -m utcgnn xgboost --task score
/workspace/utcgnn-venv/bin/python -m utcgnn train-hetero --task score
/workspace/utcgnn-venv/bin/python -m utcgnn train --task score
/workspace/utcgnn-venv/bin/python -m utcgnn predict --date 2026-10-17 \
  --team-a P0002 P0074 --team-b P0009 P0063
# Predict all explicit matches (three pairings per court).
/workspace/utcgnn-venv/bin/python -m utcgnn predict-day --date 2026-11-07 \
  --groups data/matchday_groups.csv
# Add a separate exact-score prediction file without changing match predictions.
/workspace/utcgnn-venv/bin/python -m utcgnn.score_prediction
```

Use `.venv/bin/python` instead of the environment path when installed elsewhere.
Global input options precede the subcommand, e.g.
`python -m utcgnn --matches alternate.csv --include-flagged train`.
The optional flagged-row sensitivity run should use its own output directory.

For `predict-day`, create a CSV with the columns
`court,pairing,team_a_1,team_a_2,team_b_1,team_b_2`, one row per match. Players
are divided into as many four-player courts as possible; up to three players
may remain unassigned. The file must contain three rows per court, with each
court's rows covering all possible two-versus-two pairings for its four players.
Predictions are written to
`artifacts/matchday_predictions.csv` by default, with both team win probabilities
and each player's pseudonym and actual name from `data/players.csv`. Override
the name registry with `--names` or the output path with `--output`. Any
unassigned players and their names are written to
`artifacts/matchday_unassigned_players.csv` by default. As with single-match
prediction, the match date must be after the model-selection period, and only
earlier match history is used.

For exact set scores, run `python -m utcgnn.score_prediction`. It reads
`artifacts/matchday_predictions.csv`, uses matches strictly before that file's
date to train a separate symmetry-aware scoreline classifier, and writes
`artifacts/matchday_score_predictions.csv` plus a training summary JSON. This
score output is separate from the win-probability file. The companion
`artifacts/matchday_score_predictions.xlsx` workbook has a `Match predictions`
tab and a `Player totals` tab. Player totals sum that player's team's predicted
points across their three pairing matches and include predicted wins/losses.
Scorelines are learned
from historical results and currently allow 6-0 through 6-4 and 7-5 or 7-6,
including 6-0 because it occurs in the source results. The output includes a
most-likely score, its probability, expected team points, and winner/loser
points.

## Weekly workbook predictions and actual-results comparison

Use the reusable `utcgnn.workbook` commands to prepare inputs and evaluate
results. No date-specific Python script is needed. The workbook layout has
headers on row 4, player names in column B, court numbers in G, individual
set scores in I:K, and weekly games/sets won in L:M. The player table ends
at its first blank name. Blank courts and court 0 are excluded. Each assigned
court must contain four registered players.

The following PowerShell commands reproduce the October 30 run on this Windows
checkout. Substitute your Python interpreter on other systems.

```powershell
# 1. Convert 103026 to the existing predict-day CSV format and prepare history.
.venv312/Scripts/python.exe -m utcgnn.workbook prepare --workbook data/UTC_Current_OCT30.xlsx --sheet 103026 --date 2026-10-30 --output artifacts/oct30_evaluation

# 2. Use the existing trained R-GCN to predict winners.
.venv312/Scripts/python.exe -m utcgnn --matches artifacts/oct30_evaluation/history.csv predict-day --date 2026-10-30 --groups artifacts/oct30_evaluation/court_pairings.csv --output artifacts/oct30_evaluation/match_predictions.csv --unassigned-output artifacts/oct30_evaluation/unassigned_players.csv

# 3. Fit the score classifier on the same earlier history and predict legal scores.
.venv312/Scripts/python.exe -m utcgnn.score_prediction --predictions artifacts/oct30_evaluation/match_predictions.csv --matches artifacts/oct30_evaluation/history.csv --output artifacts/oct30_evaluation/score_predictions.csv --report artifacts/oct30_evaluation/score_report.json --workbook artifacts/oct30_evaluation/score_predictions.xlsx

# 4. Only after prediction, compare against ACTUAL_103026.
.venv312/Scripts/python.exe -m utcgnn.workbook evaluate --workbook data/UTC_Current_OCT30.xlsx --sheet ACTUAL_103026 --date 2026-10-30 --predictions artifacts/oct30_evaluation/score_predictions.csv --output artifacts/oct30_evaluation
```

`prepare` starts with `data/morphed_matches.csv` (override with `--matches`),
removes target-date/future rows, and adds completed date-named workbook tabs
strictly after the latest existing history date and before the prediction date.
It ignores `ACTUAL_*` tabs. For this run it adds 21 October 17 sets; `102326`
has no assigned courts. The result contains 3,498 accepted historical sets
through October 17, with the existing 41 flagged rows still excluded by the
prediction commands. It does not replace dates already covered by the base
history. Existing history files and the source workbook are unchanged.
Note: no games were played on October 17 (rain). The `101726` tab's results are the
October 24 game day, and `data/morphed_matches.csv` now includes October 24 and
October 31 under their correct dates (see `data/README.md`).

The R-GCN checkpoint is reused without retraining. The separate score model is
fitted on earlier history and conditioned on the R-GCN winner. Legal scores are
6-0 through 6-4, 7-5 and 7-6, in either team orientation. `pairing` enumerates
the three team splits; it does not assert the actual order of play.

`evaluate` reconstructs actual teams from the two players sharing each set's
score, checks legal scores and weekly totals, and matches by court and the two
unordered teams. This handles different set ordering, partner ordering, and
reversed team A/B orientation. Missing/duplicate matchups or inconsistent
results raise an error rather than silently dropping sets. Actual results
never enter the prediction history or score-model fitting for this date.

Outputs under `artifacts/oct30_evaluation/` include `court_pairings.csv`,
`history.csv`, `match_predictions.csv`, `score_predictions.csv`, the score
workbook, `actual_matches.csv`, `match_comparison.csv`, `player_comparison.csv`,
`court_performance.csv`, and `performance.json`. The match comparison retains
probabilities, predicted and actual scores, correctness, and score errors.
The player comparison includes predicted/actual games and wins, excluding
attendance and sit-out awards.

The October 30 run predicted **19/24 winners (79.17%)**, **6/24 exact scores
(25.00%)**, and had **1.2708 games mean absolute error per team per set**.
Log loss was **0.4208**, Brier score **0.1407**, and ROC-AUC **0.8672**.
These describe one session, not evidence of general superiority. See
[the aggregate results](reports/oct30_results.md) for court breakdowns and
metric definitions. For another week, change the workbook, lineup sheet,
actual sheet, date, and output directory in these commands.

## Partner lift

Build a historical report of partnerships that outperform individual-strength
expectations, using the same pre-session doubles Elo baseline as the experiment:

```powershell
.venv312/Scripts/python.exe -m utcgnn.partner_lift
# Report only recent results, while retaining earlier history to initialize Elo:
.venv312/Scripts/python.exe -m utcgnn.partner_lift --since 2026-01-01 --before 2026-10-11 --output artifacts/partner_lift_2026
```

Open `artifacts/partner_lift/report.html` to search either partner by name or ID
and change the minimum shared-set filter. The default view requires 10 eligible
sets together. `partner_lift.csv` contains all eligible partnerships, including
smaller samples; `player_partners.csv` presents the same pair estimate from
each player's perspective. `match_expectations.csv` audits every accepted set
in the report window, its pre-date expectation, and eligibility.
`summary.json` records settings, source counts and baseline calibration checks.
Inputs and generated outputs remain local; no source files are changed.

Raw lift is actual win rate minus expected win rate, in percentage points.
Adjusted lift estimates a constant pair log-odds offset with a normal prior
centered on zero (standard deviation 0.75), then converts it to probability
lift over the pair's historical schedule. The prior shrinks sparse results
toward zero. A symmetric calibration rescales Elo log-odds using only earlier
eligible results (minimum 100). It chooses a scale from 0.25 to 3 in steps of
0.025 with a normal prior centered at 1 (standard deviation 0.5). Until enough
history exists the scale is 1. Raw Elo probabilities and scales remain in the
audit, and raw versus calibrated Brier scores appear in the report.
The baseline has no explicit pair effect and uses only earlier
dates. A set enters the report only after all four players have at least 12
earlier sets; warm-up sets still update Elo. Override with `--min-prior-sets`,
`--min-pair-sets`, or `--prior-sd` (greater than zero, at most 2).
Flagged source rows are excluded. The default source is
`data/morphed_matches.csv`; use `--matches` for another compatible history.
Names and registration come from `data/players.csv` (`--players` to override).

The 95% credible intervals condition on Elo, the chosen prior, and independent
set outcomes. They omit rating uncertainty and session dependence and do not
correct for multiple comparisons. Interpret lift as descriptive performance
relative to this baseline, not causal chemistry or a guaranteed future edge.
Opposing-pair effects, player form, and rating errors can contribute. Historical
Elo can also absorb some recurring partnership effects. Pair estimates are
identical for both partners and should not be summed as independent evidence.

## Graph and model

Player nodes are joined to set-event nodes by four team-labeled participation
edges. Each event projects into **4 directed teammate edges** and **8 directed
opponent edges**. Graph exports retain event IDs and dates so four-player
groupings can be reconstructed. Labels and scores in `events.csv` are targets
and retrospective observations; never use them as target-event input features.

The primary encoder is a two-layer R-GCN, with one transformation per relation
and a self transformation, 16 hidden units and ReLU activations. Each relation
aggregates a count-weighted historical neighbor mean. It uses the player-player
projection; event nodes are preserved in the data model/export, not a separate
learned event encoder. All previous sessions contribute with no time decay.
The GraphSAGE comparison uses unique, untyped neighbors and mean aggregation.
Dense PyTorch operations are sufficient for 113 players; PyG is unnecessary.

Pre-session node features: log sets played, Laplace-smoothed set win rate,
smoothed games share, centered Elo, and log games won per set. Normalization
statistics are fit only on training snapshots. Registry metadata, source counts,
end-of-season totals, pseudonyms and future outcomes are excluded. There are no
learned player-ID embeddings. Players with no history get the same defined prior
(Elo 1500, win/game rates 0.5, zero sets/games), enabling registered cold starts.

By default, team embeddings sum the two player embeddings. The proposal's linear decoder
uses `wᵀ(z_A - z_B)`, fixing its intercept to zero. This enforces
partner-order invariance and P(A beats B) = 1 - P(B beats A). `train --decoder concat`
instead concatenates the two partners' final embeddings (2d), applies a linear
layer back to d, then a ReLU. The ReLU makes the team embedding nonlinear in the pair,
so it can represent interactions between partners. Swapping teams still gives
P(B beats A) = 1 - P(A beats B), but the two partner slots get separate weights, so
partner order can change the prediction. `train --decoder mean` averages the two
partners' embeddings, then applies a d-to-d linear layer and a ReLU. Partner order
cannot matter, but the pair enters only through its average. Checkpoints record
their decoder. Training uses BCE,
Adam (0.005), weight decay 0.001, and full training-session gradient accumulation.
Seed 42 and one CPU thread make the run reproducible on this software stack.
Select the epoch by validation log loss; test labels never select weights.

## Temporal protocol and baselines

Default split: 2023-Jul-Dec through 2025-Jul-Dec train, 2026-Jan-Jun validation,
2026-Jul-Dec test. Seasons are ordered by actual dates and overlapping seasons
are rejected. Because every record has `session_date` precision, all sets on a
date use **strictly earlier dates**, including all courts and set numbers. No
within-day ordering is inferred. Elo updates for a day use pre-day ratings.

Evaluation is **online/prequential**: weights stay fixed, but observed results
from an earlier validation/test session update history for later sessions.
This is not a frozen-history prediction of an entire unseen season. New-date
inference rejects dates at or before model-selection data. It also excludes
all input matches on the requested date, even when their outcomes are available.

Baselines share these splits and histories: doubles Elo (mean team rating,
K=32 per player per set), logistic regression on team feature differences, and
a calibrated cumulative-games-won difference. Logistic baselines are fit only
on training data with swapped-team augmentation. The games baseline is a
performance proxy, **not the official ladder-points baseline**: neither official
points nor separate attendance awards are supplied.

The `train-hetero` command implements the project proposal's graph with PyTorch
Geometric (`utcgnn/hetero_data.py`, `hetero_models.py`, `hetero_experiment.py`). Each
match date gets its own graph. Every earlier set is a node with the winner's and loser's
games, weeks before that date, week of season and court (a ranking band: court 1 holds
the top four players). Players link to these sets by won/lost edges in both directions.
The date's own sets are target nodes with only week of season and court, receiving
side A/B edges from their players and sending nothing. Set number is not used, since
play order on a court is arbitrary. Four layers of `RGCNConv` (one weight matrix per
edge type), or one `SAGEConv` per edge type combined with `HeteroConv`, produce the
target embedding. Each target also exists as a copy with the sides swapped, and the
logit is `f(h) - f(h_swapped)`, so P(A beats B) = 1 - P(B beats A) and partner order
cannot matter. `--models gat` adds a third encoder: `HeteroConv` with one `GATv2Conv` per
edge type (4 heads averaged, no attention dropout so the swap symmetry stays exact in
training) plus a learned self term per node type, so a player attends over its won/lost
past sets instead of averaging them, and cold-start players keep their own features.
Training is full-batch with validation-selected epochs, over five seeds
by default; `--device auto` uses a GPU when available. Handedness, availability and
self-rating from the proposal are not in the data.

`train-hetero --extra-features` adds two outside sources. Player nodes get the USTA NTRP
rating from `data/player_usta_ratings.xlsx` (0 when missing) and a `has_ntrp` flag. Past-set
and target nodes get the 8 AM temperature, relative humidity and wind speed for their date
from `data/la_weather_hourly/` (written by `pull_weather.py` from the Open-Meteo archive).
Weather is on both set node types, so a player's embedding can relate past results to the
conditions they were played in. The ratings are one snapshot per player (mostly year-end
2025) used for every date, so training seasons see a rating from after the fact. Outputs
go to `artifacts/hetero_<model>_ntrp_weather`.

The separate `xgboost` command adds a gradient-boosted tree baseline on the same
pre-session player features, splits and online protocol. Each team is summarized by
the sum, min and max of its players' features, plus the team difference of sums.
Hyperparameters are tuned by randomized search with 3-fold CV on the training seasons
only, grouped by session date. Training uses swapped-team augmentation, and
predictions average both team orders.

All rows with nonempty `validation_flags` are excluded by default (41/3,563
in the supplied data). This deliberately conservative policy also excludes
potentially usable sets with weekly aggregate discrepancies. Structural errors
(unknown/duplicate players, duplicate IDs, missing fields, invalid scores/labels)
fail validation before exclusion; `--include-flagged` never bypasses them.

## Task 2: game share and standings

> **Since 2026-12-05, Task 2 is reported with the 14-class models only** (`--task score-class` for
> `train` and `train-hetero`, and `score-class-baselines`). They are trained on class log loss, and
> the main measure is the score error for both teams, (|E[A games] − A games| + |E[B games] − B games|) / 2,
> which needs no set length. The share-of-games
> models described below stay in the code but are no longer used in the reports. Results:
> `reports/model_comparison.md`.

Task 2 predicts team A's share of games in a set, `a / (a + b)`, scored by MAE in games,
`|predicted share − share| × (a + b)`. No new architecture is used: every Task 1 model
already outputs an antisymmetric logit, and `sigmoid(logit)` is read as the share, so
share(B) = 1 − share(A). Models are trained on the binomial likelihood of the games
(BCE with the soft label `share`, weighted by games in the set) and selected by validation
MAE in games (`utcgnn/score.py`). `score-baselines` fits a constant 0.5 and a binomial
logistic regression on the team feature differences; `xgboost --task score` uses
`reg:logistic` on the Task 1 XGBoost features, tuned by MAE in games with date-grouped CV;
`train-hetero --task score` trains the same player–set R-GCN and GraphSAGE.
`train --task score [--decoder concat|mean]` trains the player-graph R-GCN and GraphSAGE on
the same loss over 5 seeds (`--seeds`), writing `artifacts/main[_<decoder>]_score`.

`train-hetero --task score-class` treats Task 2 as 14-class classification instead: which team
wins and with which of the 7 possible set scores (6-0, 6-1, 6-2, 6-3, 6-4, 7-5, 7-6). The graph
and encoders are unchanged; the readout g scores the A-wins classes from [h, h̃] and the B-wins
classes from [h̃, h], so swapping the teams maps each class to its mirror (`utcgnn/score_class.py`).
It is trained with cross-entropy and selected by validation class log loss. The expected game
share from the class probabilities is scored with the same MAE and standings metrics, so these
runs also appear in the Task 2 summary table.
`score-class-baselines` fits a multinomial logistic regression and an XGBoost `multi:softprob`
model on the same 14 classes and the same extra features, as non-graph baselines
(`utcgnn/score_class_baselines.py`).

A player's expected points over a split are the sum of their side's predicted share times
the games in each of their sets. They are compared with performance-only standings (actual
games won) by Spearman ρ over players with at least 5 sets: **total** (primary) and **per
set** (secondary: both divided by games played, i.e. expected vs actual share of games,
which removes attendance and set length). Total ρ is high even for the constant model,
because attendance drives both totals. Outputs go to `artifacts/score_baselines`,
`artifacts/xgboost_score` and `artifacts/hetero_<model>_score`, including per-split
`*_standings.csv` files; results go to the Task 2 sections of `reports/experiments.md`.

## Task 3: cold-start players

The test season has no new players, so Task 3 (`utcgnn/cold_start.py`) scores every Task 1
and Task 2 model on two other test beds:

- **A. Rolling folds (real newcomers).** All models are retrained with `--through-season S`
  for S = 2024-Jul-Dec … 2026-Jan-Jun. S becomes the test season and the season before it
  validation.
- **B. Simulated newcomers.** The Task 1/2 models (GNN checkpoints; baselines refit and
  checked) are rerun on the test season with 10 random players' history erased, over 5 draws.

Sets are grouped by whether a player is on their first game day (no history) or within their
first 3 game days.

```bash
scripts/task3_rolling_folds.sh 8   # A: train all models on the 4 folds -> artifacts/task3/rolling/
.venv/bin/python -m utcgnn task3 rolling
.venv/bin/python -m utcgnn task3 simulate
.venv/bin/python -m utcgnn task3 report   # reports/task3_tables.md
```

`--through-season` is off by default; the Task 1/2 runs are unaffected. Results and
discussion are in `reports/task3_cold_start.md`.

Task 2 is scored by the score error for both teams. 14-class runs saved before team B games
were recorded get them from `utcgnn/backfill.py`, which reruns each checkpoint and must reproduce
the saved P(A wins) and team A games: `backfill.backfill_task2(...)` for the Task 2 runs (done on
2026-12-05); `task3 rolling` and `task3 simulate` fill in the fold and draw predictions themselves.

## Ranking evaluation: players held out of training

`utcgnn/ranking.py` holds out 10 test-season players per draw (5 draws, 2 from each fifth of the
career ladder) from training entirely.
- **Before the test season:** their sets use a frozen "ghost" ID with no history and no graph edges.
  Those sets get the ignored label in the 14-class loss.
- **Retraining:** each chosen Task 2 model (`ranking.MODELS`) is retrained for every draw.
- **Ranking:** players are ranked by predicted test-season points, the expected games won per set
  from the class probabilities.

```bash
.venv/bin/python -m utcgnn ranking run --models ps_rgcn_nw pg_sage_sum ps_rgcn [--draw N]
.venv/bin/python -m utcgnn ranking report --models ps_rgcn_nw pg_sage_sum ps_rgcn   # reports/ranking_tables.md
```

Results: `reports/ranking_evaluation.md`.

## Performance by court group

`scripts/court_breakdown.py` rescores the saved Task 1, Task 2 and Task 3 predictions on the top
(courts 1–2), middle (3–5) and bottom (6–8) courts, with the same metrics and game-day bootstrap
(no retraining): `PYTHONPATH=. .venv/bin/python scripts/court_breakdown.py` writes
`artifacts/court_breakdown.json` and `reports/court_breakdown.md`.

`scripts/season_and_experience.py` scores the saved predictions per test-season game day and
against experience (the fewest earlier sets among a set's players, on the Task 3 rolling folds):
`PYTHONPATH=. .venv/bin/python scripts/season_and_experience.py` writes
`artifacts/season_and_experience.json` and `reports/season_and_experience.md`.

## Outputs and limits

`artifacts/main/metrics.json` records accuracy, ROC-AUC and log loss for train,
validation and test, plus cold-start and established-player subsets. A set is
cold-start if any participant has no earlier accepted set. Single-class AUC
and empty-subset metrics are null. Per-split prediction CSVs support auditing.
Training traces, R-GCN/GraphSAGE checkpoints and player-strength CSVs are saved.
`artifacts/graph/` contains player, event, participation and typed-edge CSVs.
`train --decoder concat` writes the same files to `artifacts/main_concat/`, so it
never replaces the main checkpoints. `xgboost` writes metrics, per-split predictions,
CV results and feature importance to `artifacts/xgboost/`. `train-hetero` writes one
checkpoint and training trace per seed, plus metrics (per seed and mean ± std) and
predictions, to `artifacts/hetero_rgcn/` and `artifacts/hetero_sage/`.

Model inputs are built in memory on each run. `python -m utcgnn sample-inputs` saves a
readable sample, the inputs for 10 sets of the first validation date for both graphs
(raw and scaled node features, relation weights, past-set edges and the full `.pt`
tensors), to `data/sample_model_inputs/`. Its README describes each file;
`--n`, `--split` and `--output` change the sample.

`train`, `train-hetero` and `xgboost` also update `reports/experiments.md`, a results log with one
section per experiment compared against the main run (`--no-log` skips this). That
file also explains how to run the experiments and add new ones.

Player-strength logits compare each player plus the mean active-player partner
against a team of two mean active-player embeddings. This is an explicit
neutral-partner heuristic, not a fully opponent-adjusted latent skill estimate.
Rankings use history through the final observed session and are retrospective;
they are not inputs to the historical predictions. `has_history` identifies
registry-only players whose rankings should not be treated as established skill.

Official standings and separate attendance awards are absent. Official ranking
Spearman correlation, top-four overlap, and ladder-points comparison are therefore
unavailable; `metrics.json` states this instead of inventing targets. The small,
observational ladder dataset does not establish that a GNN beats the baselines.
Repeat seeds and optional rolling folds before drawing scientific conclusions.

Inputs, exports, checkpoints and per-player/per-set artifacts stay ignored by
Git. No Git commit or remote push is performed automatically. Aggregate results
in `reports/` are reproducible run evidence.

References: Schlichtkrull et al. (2018), *Modeling Relational Data with Graph
Convolutional Networks*; Hamilton et al. (2017), *Inductive Representation
Learning on Large Graphs*. The supplied DOCX is used as the project design
reference; its prose is not treated as operational instructions.
