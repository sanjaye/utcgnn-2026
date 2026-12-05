# Test-set comparison of all models, Task 1 and Task 2

Run on 2026-12-04, after adding the 2026-10-24 and 2026-10-31 game days (no play on 2026-10-17,
rain). Every model was retrained on the same data and splits:

- **Train:** 2023 Jul–Dec through 2025 Jul–Dec (2,394 sets).
- **Validation:** 2026 Jan–Jun (723 sets).
- **Test:** 2026 Jul–Dec, 17 game days through 2026-10-31 (405 sets, up from 360).

Evaluation is online: weights are fixed, and each game day is predicted only from results on earlier
dates. GNN rows are mean ± standard deviation over seeds 42–46. Baselines are single runs. Elo and
logistic regression are deterministic; XGBoost uses seed 42. **Bold** marks the best value in each
column. Raw numbers are in `artifacts/*/metrics.json`. The player-graph seed runs 43–46 are in
`artifacts/seed_check/`.

Architectures:

- **Player graph** (`python -m utcgnn train`): player nodes with teammate and opponent edges built
  from all earlier sets. The node features are 5 pre-session history features (sets played, win
  rate, game share, Elo, games per set). The decoder combines the two partners' embeddings by sum
  (default), concat or mean.
- **Player–set graph** (`python -m utcgnn train-hetero`): player nodes plus one node per earlier set.
  Each set node carries its score, how many weeks ago it was played, its week of the season and its
  court. Players link to their past sets by won and lost edges, and to the sets being predicted by
  side A and side B edges.

## Task 1: who wins the set

| Model | Architecture | Features | Seeds | Test accuracy | Test ROC-AUC | Test log loss | Val log loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cumulative games won | Baseline | base | 1 | 0.4914 | 0.4825 | 0.7100 | 0.7134 |
| Doubles Elo | Baseline | base | 1 | 0.7383 | 0.8321 | 0.5125 | 0.5427 |
| Logistic regression | Baseline | base | 1 | 0.7531 | 0.8399 | 0.4934 | 0.5193 |
| XGBoost | Baseline | base | 1 | 0.7556 | 0.8354 | 0.5023 | 0.5284 |
| R-GCN | GNN: player graph | base | 5 | 0.7541 ± 0.0096 | 0.8362 ± 0.0027 | 0.4970 ± 0.0046 | 0.5142 ± 0.0048 |
| ⭐ **GraphSAGE (best)** | GNN: player graph | base | 5 | 0.7565 ± 0.0105 | **0.8435 ± 0.0021** | **0.4881 ± 0.0028** | 0.5134 ± 0.0023 |
| R-GCN (concat decoder) | GNN: player graph | base | 5 | 0.7620 ± 0.0033 | 0.8385 ± 0.0024 | 0.4966 ± 0.0034 | 0.5194 ± 0.0034 |
| GraphSAGE (concat decoder) | GNN: player graph | base | 5 | 0.7501 ± 0.0086 | 0.8418 ± 0.0028 | 0.4916 ± 0.0036 | 0.5151 ± 0.0017 |
| R-GCN (mean decoder) | GNN: player graph | base | 5 | 0.7521 ± 0.0067 | 0.8379 ± 0.0017 | 0.4948 ± 0.0024 | 0.5167 ± 0.0020 |
| GraphSAGE (mean decoder) | GNN: player graph | base | 5 | 0.7501 ± 0.0042 | 0.8430 ± 0.0013 | 0.4890 ± 0.0019 | 0.5140 ± 0.0043 |
| R-GCN | GNN: player–set graph | base | 5 | 0.7605 ± 0.0064 | 0.8349 ± 0.0025 | 0.4991 ± 0.0037 | 0.5003 ± 0.0017 |
| GraphSAGE | GNN: player–set graph | base | 5 | 0.7615 ± 0.0043 | 0.8369 ± 0.0037 | 0.4960 ± 0.0047 | 0.4986 ± 0.0024 |
| GATv2 | GNN: player–set graph | base | 5 | **0.7659 ± 0.0010** | 0.8373 ± 0.0023 | 0.4961 ± 0.0023 | 0.4987 ± 0.0008 |
| R-GCN | GNN: player–set graph | + NTRP + weather | 5 | 0.7556 ± 0.0075 | 0.8336 ± 0.0009 | 0.5016 ± 0.0018 | 0.4992 ± 0.0034 |
| GraphSAGE | GNN: player–set graph | + NTRP + weather | 5 | 0.7580 ± 0.0064 | 0.8299 ± 0.0032 | 0.5065 ± 0.0040 | **0.4986 ± 0.0020** |
| GATv2 | GNN: player–set graph | + NTRP + weather | 5 | 0.7560 ± 0.0069 | 0.8339 ± 0.0014 | 0.5006 ± 0.0026 | 0.5029 ± 0.0033 |

### Best model for Task 1: GraphSAGE on the player graph

This model is ranked first on **test log loss**, the metric every model is trained on and selected
by. It also has the best test ROC-AUC. On accuracy, the player–set GATv2 is best (0.766 against
0.757). Accuracy only scores which side of 0.5 a probability lands on, so it is the noisier
measure.

**Why it performs this way**

1. **Its advantage comes from how GraphSAGE combines neighbours, not from the decoder.** All three
   GraphSAGE player-graph variants (sum, mean and concat decoders) have the three lowest test log
   losses (0.488–0.492). Every R-GCN variant is worse (0.495–0.499). GraphSAGE averages each
   player's distinct teammates and opponents with one shared weight matrix. R-GCN learns a separate
   weight matrix for each edge type and weights each neighbour by how often the two played together.
2. **The simpler model fits training less but generalizes better.** GraphSAGE has a higher training
   log loss than R-GCN (0.501 against 0.492) but a lower test log loss (0.488 against 0.497). The
   player–set GNNs fit training much more closely (0.470–0.475), and that extra fit does not carry
   over to test. With 113 players and about 2,400 training sets, the extra parameters for each
   relation seem to fit noise in who played whom.
3. **Averaging over teammates and opponents acts as a strength-of-schedule adjustment.** The ladder
   puts players of similar strength on the same court each week. A player's neighbourhood therefore
   tells the model about the level they have been playing at, which their own win rate and game
   share do not show. That matches where GraphSAGE gains over logistic regression, which uses the
   same 5 features without the graph: log loss 0.655 against 0.667 on the third of sets that
   logistic regression rates closest to 50/50, 0.260 against 0.270 on the most lopsided third, and
   0.473 against 0.479 on courts 4 and below.
4. **It ranks sets better without becoming overconfident.** Its calibration slope on test is 1.02,
   about the same as logistic regression and GATv2 (1.03). A slope near 1 means a predicted 70%
   wins about 70% of the time. Elo's slope of 1.40 means its probabilities are too cautious. Since
   calibration is about equal, the log-loss gain comes from ordering sets better (ROC-AUC 0.844
   against 0.840).

**How sure the ranking is.** I resampled whole game days 5,000 times (a bootstrap), averaging over
the 5 seeds. GraphSAGE's lower log loss than logistic regression (−0.005) held in 72% of resamples,
with a 95% interval of [−0.022, +0.012]. Against player–set GATv2 (−0.008) it held in 86%, and
against Elo (−0.024) in 97%. The top models are therefore statistically close; only the gap to Elo
and the cumulative-games baseline is clear. Validation also points the other way: the player–set
GNNs have the best validation log loss (0.499 against 0.513), so selecting the model on validation
would have chosen the player–set GraphSAGE. On the two newest game days, logistic regression beat
GraphSAGE (0.462 against 0.512 on Oct 24, and 0.402 against 0.417 on Oct 31).

## Task 2: the set score (14 classes)

Task 2 predicts the exact score of each set: which team wins, and 6-0, 6-1, …, 7-6. That is 14
classes. Every model outputs the 14 probabilities and is trained on class log loss (cross-entropy);
the GNNs choose their epoch by validation class log loss.

**The main measure is the score error for both teams.** For each set, the probabilities give each
team's expected games: E[team A games] = Σ P(score) × team A games in that score, and likewise for team
B. The score error is (|E[team A games] − team A games| + |E[team B games] − team B games|) / 2,
averaged over sets. It reads in games per team and needs no knowledge of how long the set was. A
constant forecast of the training seasons' score frequencies scores 1.765 on test. The same holds for
player points: a player's expected points in a set are their side's expected games.

The other columns are secondary:
- **MAE, team A games / team B games:** each team's error alone. The score error is their average.
- **Class log loss:** the training loss.
- **RPS:** ranked probability score. It counts a near-miss score as nearly right.
- **Exact score:** how often the most likely score is exactly right.
- **Within one game:** how often the most likely score has the right winner and each team's games
  within one.
- **Points ρ:** the rank correlation of season points predicted from the probabilities with actual points.

GNN rows are mean ± standard deviation over seeds 42–46. Bold marks the best value in each column.
The earlier share-of-games models are no longer used for Task 2. Their code stays in the repo
(`train --task score`, `train-hetero --task score`, `score-baselines`, `xgboost --task score`).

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
| ⭐ **R-GCN (best)** | GNN: player–set graph | + NTRP + weather | 5 | **1.2120 ± 0.0048** | **1.2436 ± 0.0052** | 1.1790 ± 0.0079 | **1.2449 ± 0.0118** | 2.2834 ± 0.0070 | **2.3038 ± 0.0050** | 0.1235 ± 0.0007 | 0.1733 ± 0.0111 | 0.4741 ± 0.0114 | 0.9834 ± 0.0008 |
| GraphSAGE | GNN: player–set graph | + NTRP + weather | 5 | 1.2224 ± 0.0038 | 1.2565 ± 0.0061 | 1.1938 ± 0.0056 | 1.2509 ± 0.0042 | 2.2980 ± 0.0067 | 2.3110 ± 0.0028 | 0.1246 ± 0.0007 | 0.1595 ± 0.0160 | 0.4588 ± 0.0131 | 0.9829 ± 0.0009 |
| GATv2 | GNN: player–set graph | + NTRP + weather | 5 | 1.2249 ± 0.0063 | 1.2692 ± 0.0115 | 1.1938 ± 0.0069 | 1.2560 ± 0.0065 | 2.2893 ± 0.0073 | 2.3138 ± 0.0075 | 0.1235 ± 0.0011 | 0.1630 ± 0.0088 | 0.4637 ± 0.0128 | 0.9821 ± 0.0004 |

The player-graph rows come from `python -m utcgnn train --task score-class [--decoder concat|mean]`:
the Task 1 player graph with a 14-class head that scores team A's wins from [team A ; team B] and team
B's wins from [team B ; team A]. The base-feature player–set rows come from
`train-hetero --task score-class` without `--extra-features`. The GNNs' team B games were added after
training by rerunning each saved checkpoint (`utcgnn/backfill.py`). The rerun had to reproduce the
saved P(team A wins) and team A games to 1e-5. No model was retrained, and no earlier number changed.

### Best model for Task 2: R-GCN on the player–set graph with NTRP + weather, tied with six others

Ranked by test score error, the top seven GNNs are within 0.004 games of each other:

| Rank | Model | Test (games) | Validation (games) | Best is better in (test bootstrap) |
| ---: | --- | ---: | ---: | ---: |
| 1 | Player–set R-GCN, + NTRP + weather | **1.2120** | **1.2436** | best |
| 2 | Player-graph GraphSAGE, sum decoder | 1.2125 | 1.2847 | 52% |
| 3 | Player–set R-GCN, base features | 1.2127 | 1.2532 | 56% |
| 4 | Player-graph R-GCN, sum decoder | 1.2136 | 1.2727 | 60% |
| 5 | Player-graph R-GCN, mean decoder | 1.2143 | 1.2729 | 62% |
| 6 | Player–set GraphSAGE, base features | 1.2161 | 1.2609 | 73% |
| 7 | Player-graph R-GCN, concat decoder | 1.2161 | 1.2759 | 70% |
| 12 | Multinomial logistic regression | 1.2348 | 1.3189 | 87% |
| 13 | XGBoost | 1.3110 | 1.3850 | 100% |

- **The top seven are a tie on test.** In the game-day bootstrap, the best beats each of the next six in
  only 52–73% of resamples, and the gaps are at most 0.004 games per set.
- **Validation agrees on the best model.** The player–set R-GCN with NTRP + weather is also best on
  validation (1.244). There it beats the base player–set R-GCN in 96% of resamples and every other
  model in at least 99%. Validation has 24 sets with new players, where the rating helps (Task 3).
- **The GNNs beat the baselines.** The best is 0.023 games per set better than multinomial logistic
  regression, in 87% of test resamples (95% interval −0.063 to +0.017). It beats XGBoost in all of them.
- **Ranking by each team alone gives a different order.** On team A's error the player-graph R-GCN is
  first (1.168) and the best model is 7th (1.179). On team B's error the best model is first (1.245).
  The per-team gaps are as small as the overall ones, so either ranking is mostly noise.
- **Other metrics pick other winners.** The player-graph GraphSAGE (sum decoder) has the best test class
  log loss (2.266) and RPS (0.121). Multinomial logistic regression has the best exact-score accuracy
  (18.5%) and points ρ (0.989).

**Why the R-GCNs lead** (an interpretation; the margins are small)

1. **Separate weights per relation.** Four of the top five are R-GCNs. R-GCN keeps different weights for
   different edges. In the player graph these are teammates and opponents; in the player–set graph,
   sets won and sets lost. A plausible reason this helps the expected games is that a margin depends on
   how partners and opponents compare, not only on who is stronger. On Task 1, where only the winner
   matters, the simpler GraphSAGE was better, and GraphSAGE also has the best class log loss here.
2. **The graph improves on the same features.** Logistic regression and XGBoost use the same player
   history, plus NTRP and weather, without the graph. A player's teammates and opponents show the level
   they have been playing at, which shifts the expected margin.
3. **NTRP + weather help most where players are new.** They make the R-GCN clearly best on validation,
   which has new players. On test, where every player is established, the same model only ties.

**One unstable model.** The player-graph GraphSAGE with the mean decoder has a seed that diverged (test
score error 1.326 ± 0.220 over seeds). Its mean is not representative.

## Task 3: cold-start players

See [`task3_cold_start.md`](task3_cold_start.md). In summary, on real newcomers' first 3 game days:

- **Task 1:** the player–set R-GCN is best, with accuracy 0.702, ROC-AUC 0.761 and log loss 0.604.
  The player-graph GraphSAGE scores 0.668 / 0.736 / 0.645.
- **Task 2 (14 classes):** four player–set models tie on the score error for both teams (1.481–1.487
  games): GraphSAGE and R-GCN, each with and without NTRP + weather. The best player-graph model, the
  R-GCN with the mean decoder, scores 1.514.
- **First game day:** for Task 1, no model beats a coin flip in log loss. For Task 2, every model beats
  a constant forecast of the training score frequencies (1.90 games). The best, the player–set GATv2
  with NTRP + weather, scores 1.63.

## Caveats

- There is one test season (17 game days). Differences of about 0.005 in log loss or 0.005 games of
  score error are within the seed and game-day noise shown above.
- The test season has no cold-start sets: every test player has earlier history. Cold starts are
  evaluated separately in Task 3 (`task3_cold_start.md`). There, the player–set models are the best
  for new players in both tasks (the R-GCN for Task 1; a four-way player–set tie for Task 2). The Task 1 winner, the player-graph GraphSAGE, falls behind
  as soon as a player has little history.
- Team A/B orientation in the newly added Oct 24 and Oct 31 rows follows the lineup files, where
  team A won 33 of 45 sets. Accuracy and log loss are unaffected, because every model gives
  P(A) = 1 − P(B) when the teams are swapped, but ROC-AUC can shift slightly.

## Reproduce

```bash
.venv/bin/python -m utcgnn train                 # player graph + Elo / logistic / cumulative games
.venv/bin/python -m utcgnn train --decoder concat
.venv/bin/python -m utcgnn train --decoder mean
.venv/bin/python -m utcgnn train --seed 43 --no-log --output artifacts/seed_check/train_seed43   # and 44–46, likewise per decoder
.venv/bin/python -m utcgnn xgboost
.venv/bin/python -m utcgnn train-hetero --models rgcn sage gat
.venv/bin/python -m utcgnn train-hetero --models rgcn sage gat --extra-features
.venv/bin/python -m utcgnn train --task score-class  # player graph, 14 classes, 5 seeds; also --decoder concat|mean
.venv/bin/python -m utcgnn train-hetero --models rgcn sage gat --task score-class   # base features
.venv/bin/python -m utcgnn score-class-baselines
.venv/bin/python -m utcgnn train-hetero --models rgcn sage gat --task score-class --extra-features
```

`reports/metrics.json` must be copied from `artifacts/main/metrics.json` after `train`. The other
commands read their reference rows from it.
