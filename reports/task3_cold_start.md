# Task 3: cold-start players

How well do the Task 1 (who wins the set) and Task 2 (the set score, 14 classes) models predict sets
that include a player with little or no history? Run on 2026-12-04, data through 2026-10-31. Task 2
rescored on 2026-12-05 with the score error for both teams.

**Answer in one line:** the **player–set GNNs** are the best cold-start models once a newcomer has
played at least one game day. The player–set R-GCN is best for Task 1. For Task 2, four player–set
models tie, and the R-GCN is among them. On a newcomer's *first* game day, no model predicts the winner
better than a coin flip in log loss.

## Setup

**Cold-start groups.** A set counts if any of its four players qualifies:

- **No history:** the player has no earlier set. This is their first game day; history only updates
  after a game day ends.
- **First 3 game days:** the player is on one of their first three game days. This includes the first
  game day.
- **Established:** every player has 3 or more earlier game days (approach A only, for comparison).

The Task 1/2 test season (2026 Jul–Dec) has **no new players**. The least experienced test player
already had 15 earlier sets. Task 3 therefore uses two other test beds. The Task 1/2 splits, models
and results are unchanged; rerunning `train` and `score-baselines` reproduced their saved
predictions exactly.

| | A. Rolling folds (real new players) | B. Simulated new players |
| --- | --- | --- |
| Players | 36 real newcomers | 10 random test-season players per draw, 5 draws |
| How | Every model is retrained 4 times. The test season is each of 2024 Jul–Dec, 2025 Jan–Jun, 2025 Jul–Dec and 2026 Jan–Jun; the season before it is validation. | The players get a fresh ID for all their 2026 Jul–Dec sets, so every model sees a player with no history. Their USTA NTRP rating is kept. |
| Models | Retrained per fold: 5 seeds for GNNs, as in Tasks 1/2 | The Task 1/2 models themselves. GNNs are loaded from their checkpoints. Baselines are refit, and the refit is checked to reproduce the saved models. |
| Sets | 78 no-history, 246 first-3-days, 2,145 established | 126 no-history, 330 first-3-days (pooled over draws) |
| Strength | Real newcomers, no leakage | Same models and season as Tasks 1/2; more sets; paired comparison with full history |
| Weakness | Small; early folds train on 1–3 seasons | Optimistic: the players' earlier seasons were in training. Simulated newcomers are established players, not real beginners. |

**Primary measure:** A, first 3 game days. It covers real newcomers with the most sets. The
first-game-day group is reported, but every model is near chance there (see below).

## Accuracy and AUC

Higher is better. GNN rows are 5-seed means, and bold marks the best model in each column. Error-based tables
(log loss, MAE) follow below. Every metric for every group, including the Brier score and the share of sets
predicted within 1 game, is in `reports/task3_tables.md`. A coin flip scores accuracy ≈ 0.5 and AUC 0.5.

### Task 1: who wins the set

| Model | Architecture | Features | A first day: acc | A first day: AUC | A first 3 days: acc | A first 3 days: AUC | B first day: acc | B first day: AUC | B first 3 days: acc | B first 3 days: AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cumulative games won | Baseline | base | 0.423 | 0.466 | 0.415 | 0.426 | 0.437 | 0.428 | 0.509 | 0.514 |
| Doubles Elo | Baseline | base | 0.551 | 0.590 | 0.634 | 0.671 | 0.635 | 0.722 | 0.700 | 0.784 |
| Logistic regression | Baseline | base | 0.603 | 0.607 | 0.622 | 0.633 | 0.611 | 0.708 | 0.697 | 0.773 |
| XGBoost | Baseline | base | **0.654** | 0.639 | 0.691 | 0.713 | 0.579 | 0.661 | 0.645 | 0.712 |
| R-GCN | Player graph | base | 0.582 | 0.622 | 0.664 | 0.733 | 0.637 | 0.717 | 0.712 | 0.788 |
| GraphSAGE | Player graph | base | 0.592 | 0.631 | 0.668 | 0.736 | 0.632 | 0.716 | 0.702 | 0.783 |
| R-GCN (concat decoder) | Player graph | base | 0.587 | 0.605 | 0.675 | 0.725 | 0.633 | 0.714 | 0.716 | 0.785 |
| GraphSAGE (concat decoder) | Player graph | base | 0.587 | 0.607 | 0.662 | 0.717 | 0.622 | 0.725 | 0.709 | 0.781 |
| R-GCN (mean decoder) | Player graph | base | 0.577 | 0.589 | 0.668 | 0.726 | 0.635 | 0.707 | 0.715 | 0.784 |
| GraphSAGE (mean decoder) | Player graph | base | 0.590 | 0.621 | 0.668 | 0.728 | 0.641 | 0.713 | 0.700 | 0.778 |
| ⭐ **R-GCN** | Player–set graph | base | 0.595 | 0.633 | **0.702** | **0.761** | 0.686 | 0.765 | 0.723 | 0.804 |
| GraphSAGE | Player–set graph | base | 0.597 | 0.635 | 0.698 | 0.751 | 0.676 | 0.764 | 0.716 | 0.804 |
| GATv2 | Player–set graph | base | 0.590 | 0.630 | 0.688 | 0.749 | 0.676 | 0.759 | 0.705 | 0.795 |
| R-GCN | Player–set graph | + NTRP + weather | 0.608 | 0.636 | 0.681 | 0.750 | 0.705 | 0.782 | **0.727** | **0.809** |
| GraphSAGE | Player–set graph | + NTRP + weather | 0.585 | 0.648 | 0.666 | 0.740 | **0.708** | **0.784** | 0.719 | 0.804 |
| GATv2 | Player–set graph | + NTRP + weather | 0.600 | **0.658** | 0.673 | 0.744 | **0.708** | 0.781 | 0.719 | 0.803 |

- **Real newcomers, first 3 game days (the primary group):** the player–set R-GCN has the best accuracy
  (0.702) and AUC (0.761). It is ahead of XGBoost (0.691 / 0.713), the best player-graph GNNs
  (0.675 / 0.736) and logistic regression (0.622 / 0.633).
- **Real newcomers, first game day:** all models are close to chance. Accuracy is 0.55–0.65 and AUC
  is 0.59–0.66. XGBoost has the best accuracy (0.654), and the player–set GATv2 + NTRP + weather has
  the best AUC (0.658).
- **Simulated newcomers:** the player–set models with NTRP + weather lead, with accuracy 0.71–0.73
  and AUC 0.78–0.81. The base player–set R-GCN is up to 0.02 behind.
- **The leads within the player–set family are small.** With 246 sets, one set is 0.4 percentage
  points of accuracy.

### Task 2: the set score (14 classes)

Task 2 cold starts are judged on the score error for both teams, the Task 2 measure (tables below).
Only the 14-class models are used. Winner accuracy and AUC from their P(team A wins) are in the appendix
at the end; they repeat Task 1's question.

**Do the best models change?** Not the family. On real newcomers' first 3 game days, the player–set
R-GCN is best on accuracy, AUC and log loss in Task 1. In Task 2 it ties with three other player–set
models on the score error. NTRP + weather variants lead on simulated newcomers and on first-day AUC,
but those gaps are small and come from small samples.

## Task 1: who wins the set (log loss, lower is better)

GNN rows are 5-seed means. Bold marks the best model in each column. The last column is the
same B sets predicted with full history, as a reference.

| Model | Architecture | Features | A: first day (n=78) | A: first 3 days (n=246) | A: established (n=2,145) | B: first day (n=126) | B: first 3 days (n=330) | B: same sets, full history |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cumulative games won | Baseline | base | 1.005 | 1.135 | 0.831 | 0.740 | 0.714 | 0.689 |
| Doubles Elo | Baseline | base | 0.704 | 0.659 | 0.537 | 0.619 | 0.553 | 0.527 |
| Logistic regression | Baseline | base | 0.870 | 0.837 | 0.540 | 0.681 | 0.580 | 0.517 |
| XGBoost | Baseline | base | **0.701** | 0.629 | 0.529 | 0.718 | 0.646 | 0.531 |
| R-GCN | Player graph | base | 0.839 | 0.674 | 0.496 | 0.749 | 0.586 | 0.497 |
| GraphSAGE | Player graph | base | 0.798 | 0.645 | **0.492** | 0.729 | 0.586 | 0.500 |
| R-GCN (concat decoder) | Player graph | base | 0.890 | 0.689 | 0.494 | 0.742 | 0.587 | 0.509 |
| GraphSAGE (concat decoder) | Player graph | base | 0.846 | 0.680 | 0.493 | 0.691 | 0.583 | 0.520 |
| R-GCN (mean decoder) | Player graph | base | 0.866 | 0.686 | 0.498 | 0.763 | 0.591 | 0.507 |
| GraphSAGE (mean decoder) | Player graph | base | 0.812 | 0.658 | 0.493 | 0.736 | 0.593 | 0.506 |
| ⭐ **R-GCN** | **Player–set graph** | base | 0.757 | **0.604** | 0.492 | 0.609 | 0.547 | 0.494 |
| GraphSAGE | Player–set graph | base | 0.792 | 0.630 | 0.495 | 0.608 | **0.540** | 0.490 |
| GATv2 | Player–set graph | base | 0.791 | 0.627 | 0.497 | 0.612 | 0.549 | 0.496 |
| R-GCN | Player–set graph | + NTRP + weather | 0.783 | 0.640 | 0.500 | **0.592** | 0.543 | 0.479 |
| GraphSAGE | Player–set graph | + NTRP + weather | 0.751 | 0.636 | 0.499 | 0.601 | 0.549 | 0.489 |
| GATv2 | Player–set graph | + NTRP + weather | 0.748 | 0.634 | 0.502 | 0.605 | 0.547 | 0.489 |

A 50/50 guess scores 0.693.

**Best: player–set R-GCN (base features).**

- On the primary group (A, first 3 days) it scores 0.604 ± 0.020 over seeds.
- In a session-blocked bootstrap, it beats every player-graph GNN and logistic regression in at
  least 98% of resamples. It beats Elo in 96% of resamples and XGBoost in 82%.
- On B it is 0.017 behind the best model on the first day and 0.007 behind on the first 3 days.
  Every player–set model lands within 0.02 of the column best there, so the gap between the two GNN
  families matters more than the choice within the family.
- Established sets look like the Task 1 result: the player-graph GraphSAGE is best (0.492).
  R-GCN ties it (bootstrap 53%).

## Task 2: the set score (score error for both teams, lower is better)

14-class models only. The score error of a set is (|E[team A games] − team A games| + |E[team B games] −
team B games|) / 2, where E[team A games] = Σ P(score) × team A games in that score. It is in games
per team and needs no set length. GNN rows are means over 5 seeds; bold marks the best in each column.
A constant forecast of the training seasons' score frequencies scores 1.90 (first day), 1.90 (first 3
days) and 1.83 (established) on A. Each team's error alone is in `reports/task3_tables.md`.

**A, real newcomers** (78 first-day sets, 246 first-3-days sets, 2,145 established sets)

| Model | Graph | First day | First 3 days | Established |
| --- | --- | ---: | ---: | ---: |
| Logistic regression (multinomial), + NTRP + weather | Baseline | 1.713 | 1.599 | 1.387 |
| XGBoost, + NTRP + weather | Baseline | 1.712 | 1.595 | 1.423 |
| R-GCN | Player graph | 1.776 | 1.545 | 1.279 |
| GraphSAGE | Player graph | 1.736 | 1.530 | 1.286 |
| R-GCN, concat decoder | Player graph | 1.776 | 1.523 | 1.260 |
| GraphSAGE, concat decoder | Player graph | 1.779 | 1.566 | 1.292 |
| R-GCN, mean decoder | Player graph | 1.744 | 1.514 | **1.250** |
| GraphSAGE, mean decoder | Player graph | 1.774 | 1.599 | 1.357 |
| R-GCN | Player–set graph | 1.724 | 1.483 | 1.260 |
| GraphSAGE | Player–set graph | 1.695 | 1.487 | 1.269 |
| GATv2 | Player–set graph | 1.728 | 1.518 | 1.293 |
| R-GCN, + NTRP + weather | Player–set graph | 1.672 | 1.485 | 1.270 |
| GraphSAGE, + NTRP + weather | Player–set graph | 1.642 | **1.481** | 1.271 |
| GATv2, + NTRP + weather | Player–set graph | **1.631** | 1.530 | 1.330 |

**B, simulated newcomers** (126 first-day sets, 330 first-3-days sets). The full-history column is the
same first-3-days sets predicted with each player's full history.

| Model | Graph | First day | First 3 days | First 3 days, full history |
| --- | --- | ---: | ---: | ---: |
| Logistic regression (multinomial), + NTRP + weather | Baseline | 1.459 | 1.389 | 1.227 |
| XGBoost, + NTRP + weather | Baseline | 1.592 | 1.514 | 1.346 |
| R-GCN | Player graph | 1.505 | 1.306 | 1.146 |
| GraphSAGE | Player graph | 1.509 | 1.320 | 1.174 |
| R-GCN, concat decoder | Player graph | 1.498 | 1.314 | 1.161 |
| GraphSAGE, concat decoder | Player graph | 1.496 | 1.324 | 1.187 |
| R-GCN, mean decoder | Player graph | 1.455 | 1.290 | 1.153 |
| GraphSAGE, mean decoder | Player graph | 1.602 | 1.436 | 1.317 |
| R-GCN | Player–set graph | 1.402 | 1.281 | 1.149 |
| GraphSAGE | Player–set graph | 1.414 | 1.306 | 1.164 |
| GATv2 | Player–set graph | 1.417 | 1.326 | 1.171 |
| R-GCN, + NTRP + weather | Player–set graph | 1.380 | **1.273** | 1.124 |
| GraphSAGE, + NTRP + weather | Player–set graph | 1.383 | 1.288 | 1.139 |
| GATv2, + NTRP + weather | Player–set graph | **1.377** | 1.318 | 1.145 |

**Best: the player–set models, with no single winner.**

- **Real newcomers, first 3 game days (the primary group):** four player–set models tie.
  - GraphSAGE + NTRP + weather 1.481, R-GCN 1.483, R-GCN + NTRP + weather 1.485, GraphSAGE 1.487.
  - In the game-day bootstrap, the nominal best beats the other three in only 53–62% of resamples.
  - It beats both baselines (1.595–1.599) in 100% of resamples and the player-graph models (1.514–1.599)
    in 86–100%.
- **Simulated newcomers:** the player–set R-GCN + NTRP + weather is best on the first 3 days (1.273). The
  base R-GCN (1.281) beats it in 25% of resamples. On the first day, the three player–set models with
  NTRP + weather lead (1.377–1.383, bootstrap 56–66%), because every simulated newcomer keeps their
  rating.
- **Established sets:** the player-graph R-GCN with the mean decoder is best (1.250). It beats the
  player–set R-GCN (1.260) in 99% of resamples, by 0.010 games.
- **Real newcomers, first game day:** the player–set GATv2 + NTRP + weather is best (1.631). Every
  model beats the constant forecast (1.90): the player-graph models score 1.74–1.78 and the baselines 1.71.

**What changed from the team A error.** It used to be the only measure. The player–set R-GCN (base
features) was then the single best on A's first 3 days, at 1.538. Adding team B's error moves the
player–set models with NTRP + weather level with it. The player-graph models also no longer look close
to the constant forecast on the first day: their team A error was poor (1.92–1.97), but their team B
error is not.

## Why the player–set R-GCN handles cold starts best

1. **A newcomer is described by their actual results, not by smoothed averages.**
   - In the player–set graph, each set a newcomer has played becomes a past-set node. It carries the
     score and how many weeks ago it was played, and it links to the player through a `won_in` or
     `lost_in` edge.
   - After one game day (about 3 sets), the model already sees *how* the newcomer won or lost.
   - The player graph and the baselines see only cumulative features. Those are smoothed toward
     average: win rate (w+1)/(s+2) and Elo starting at 1500 with ±32 steps. Three sets barely move
     them.
   - This is why the player–set models pull ahead on first 3 days. In A they score 0.60–0.64,
     against 0.65–0.69 for player-graph GNNs and 0.84 for logistic regression.
2. **R-GCN keeps separate weights for won and lost sets.** With only a few sets, the sign and margin
   of each result is most of the information, and a typed edge passes it on directly. GraphSAGE and
   GATv2 in the player–set graph use the same edge types, and they are close behind (0.627–0.630).
3. **The player-graph GNNs are unstable when a player has no history.**
   - A newcomer there is a node with no edges and default features. Such rows make up only about 7%
     of training sets, so the model is extrapolating.
   - With erased history (B, first day) their log loss jumps from about 0.57 to 0.69–0.76. The seed
     spread is ±0.05–0.07, against ±0.01–0.02 for the player–set models.
   - The player–set models fall back to how the other three players and tonight's court have done.
     They lose less (0.06) and are steady across seeds.
4. **Task 2 shows where the past-set nodes matter.**
   - **Established players:** the player-graph 14-class R-GCNs match or beat the player–set R-GCN
     (1.250–1.279 against 1.260 games on A's established sets), and tie with it on the main Task 2
     test season.
   - **Players with little history:** the gap opens. On A's first 3 days the player graph scores
     1.514–1.599 against 1.481–1.487 for the best player–set models; on B's first day, 1.455–1.602
     against 1.377–1.417.
   - **Real newcomers' first day:** the player-graph models score 1.74–1.78, the player–set models
     1.63–1.73, and a constant forecast 1.90.
   - A newcomer's few scored sets are informative only when the model sees them one by one.

## Cold starts are still hard: what the first game day shows

- **No model beats a coin flip on a real newcomer's first day in log loss.** The best are XGBoost
  (0.701) and Elo (0.704), against 0.693 for a 50/50 guess. AUC is 0.59–0.66, so there is some
  ranking signal from the other three players.
- **The probabilities are too confident, not biased.**
  - Real newcomers' teams won 57% of the sets where only one side had a newcomer (61 sets). The
    models predict 0.47–0.62 for those teams on average.
  - The loss comes from confident predictions about a player of unknown level. Logistic regression
    is the most confident and scores worst (0.870).
- **Simulated newcomers are easier than real ones.** The same models score about 0.61 on B's first
  day, against 0.75–0.79 on A's. B's "newcomers" are established players with a known NTRP and a
  typical court placement. Real beginners vary more, and only 54% have an NTRP rating.
- **NTRP + weather helps on simulated newcomers, where everyone has a rating, and helps little or not
  at all on real ones.**
  - B first day: R-GCN 0.592 with NTRP + weather against 0.609 without.
  - A first day: GraphSAGE and GATv2 improve by about 0.04. R-GCN gets worse.
  - With 78 sets, none of these differences is reliable. A rating for every newcomer, collected at
    signup, would be the most direct improvement.
- **Task 2 is better than chance on the first day.** Every 14-class model beats a constant forecast of
  the score frequencies (1.90 games). The three best on A's first day all use NTRP + weather (1.63–1.67),
  which suggests the rating helps predict a newcomer's margin even where it does not help pick the
  winner.
- **Possible fix (not tried):** recalibrate or shrink predictions toward 0.5 for sets with a
  first-day player. It should bring first-day log loss to about 0.69 or below without changing the
  rankings.

## Caveats

- **Small samples.** A has 78 first-day and 246 first-3-days sets from 36 newcomers. Fold 2025
  Jul–Dec contributes only 3 and 9 of them. Read the first-day column as indicative only.
- **Unequal training data.** The early folds train on fewer seasons: the 2024 Jul–Dec fold trains on
  1 season and validates on 1. Pooling mixes stronger and weaker models, but every model gets the
  same folds.
- **B is optimistic.** The players' earlier seasons were in training, and the GNN weights may encode
  patterns of these specific players through their partners.
- **Task 2 uses the 14-class models only.** The earlier share-of-games models are no longer reported; their
  code is still in the repo.
- **Team B games for the GNNs were added after training.** Each seed's checkpoint was rerun on the same
  data (`utcgnn/backfill.py`). The rerun had to reproduce the saved P(team A wins) and expected team A
  games (to 1e-5) before its team B games were used. No model was retrained.

## Files and reproduction

- **Full tables:** `reports/task3_tables.md`, with ± seed spreads, bootstrap results for every model
  and per-draw players.
- **Raw numbers:** `artifacts/task3/rolling/summary.json` and `artifacts/task3/simulated/summary.json`.
- **Code:** `utcgnn/cold_start.py` (method notes in its docstring), the `--through-season` option,
  `scripts/task3_rolling_folds.sh` and `tests/test_cold_start.py`.

```bash
scripts/task3_rolling_folds.sh 8               # A: retrain all models on 4 folds (about 2 h on CPU with 8 parallel jobs)
.venv/bin/python -m utcgnn task3 rolling        # A: score cold-start groups
.venv/bin/python -m utcgnn task3 simulate       # B: 5 draws x 10 players (about 20 min)
.venv/bin/python -m utcgnn task3 report         # rewrite reports/task3_tables.md
```

## Appendix: Task 2 cold-start winner accuracy and AUC

These metrics use each 14-class model's P(team A wins), the sum of its 7 A-wins class probabilities. They
repeat Task 1's question, so Task 3 judges Task 2 on the score error for both teams. Higher is better.

**A, real newcomers**

| Model | Graph | First day: winner accuracy | First day: winner AUC | First 3 days: winner accuracy | First 3 days: winner AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression (multinomial), + NTRP + weather | Baseline | 0.590 | 0.644 | 0.638 | 0.703 |
| XGBoost, + NTRP + weather | Baseline | **0.628** | 0.660 | 0.679 | 0.728 |
| R-GCN | Player graph | 0.564 | 0.599 | 0.667 | 0.724 |
| GraphSAGE | Player graph | 0.590 | 0.632 | 0.661 | 0.727 |
| R-GCN, concat decoder | Player graph | 0.577 | 0.600 | 0.667 | 0.724 |
| GraphSAGE, concat decoder | Player graph | 0.577 | 0.607 | 0.629 | 0.703 |
| R-GCN, mean decoder | Player graph | 0.585 | 0.626 | 0.661 | 0.731 |
| GraphSAGE, mean decoder | Player graph | 0.546 | 0.585 | 0.636 | 0.689 |
| R-GCN | Player–set graph | 0.597 | 0.632 | **0.700** | **0.746** |
| GraphSAGE | Player–set graph | 0.597 | 0.638 | 0.674 | 0.744 |
| GATv2 | Player–set graph | 0.585 | 0.615 | 0.677 | 0.738 |
| R-GCN, + NTRP + weather | Player–set graph | 0.621 | 0.660 | 0.686 | 0.743 |
| GraphSAGE, + NTRP + weather | Player–set graph | 0.613 | 0.668 | 0.670 | 0.741 |
| GATv2, + NTRP + weather | Player–set graph | 0.615 | **0.668** | 0.659 | 0.728 |

**B, simulated newcomers**

| Model | Graph | First day: winner accuracy | First day: winner AUC | First 3 days: winner accuracy | First 3 days: winner AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression (multinomial), + NTRP + weather | Baseline | 0.659 | 0.728 | 0.700 | 0.772 |
| XGBoost, + NTRP + weather | Baseline | 0.651 | 0.701 | 0.685 | 0.745 |
| R-GCN | Player graph | 0.616 | 0.712 | 0.699 | 0.787 |
| GraphSAGE | Player graph | 0.621 | 0.698 | 0.695 | 0.771 |
| R-GCN, concat decoder | Player graph | 0.635 | 0.716 | 0.712 | 0.783 |
| GraphSAGE, concat decoder | Player graph | 0.614 | 0.705 | 0.696 | 0.771 |
| R-GCN, mean decoder | Player graph | 0.652 | 0.732 | 0.719 | 0.795 |
| GraphSAGE, mean decoder | Player graph | 0.586 | 0.659 | 0.661 | 0.736 |
| R-GCN | Player–set graph | 0.676 | 0.760 | 0.718 | 0.808 |
| GraphSAGE | Player–set graph | 0.678 | 0.763 | 0.717 | 0.806 |
| GATv2 | Player–set graph | 0.667 | 0.758 | 0.704 | 0.799 |
| R-GCN, + NTRP + weather | Player–set graph | 0.711 | 0.776 | **0.739** | **0.816** |
| GraphSAGE, + NTRP + weather | Player–set graph | **0.716** | 0.772 | 0.732 | 0.813 |
| GATv2, + NTRP + weather | Player–set graph | 0.713 | **0.778** | 0.721 | 0.807 |
