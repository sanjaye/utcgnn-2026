# Ranking evaluation: players held out of training

From the milestone report: hold out a subset of players from training entirely, rank them at test time
by their predicted total games, and correlate that with their actual ranking. Run on 2026-12-05 on the
2026 Jul–Dec test season (through Oct 31) with the top three Task 2 models by the score error for both
teams.

**Result.** All three models rank players they never trained on about as well as players they know.
- **Season points:** they rank 10 held-out players with Spearman ρ 0.94–0.96, against 0.95–0.97 with
  full history.
- **Rank placement:** they place held-out players within 3.1–3.3 ranks of their true position out of
  63, against 2.3–2.6 with full history and 4.9 from attendance alone.
- **Points per set (skill alone):** held-out ρ is 0.81–0.88, against 0.84–0.85 with full history.
- **The three models are indistinguishable here.**

## Setup

- **Points:** in each set, every player gets the games their side won (6-4: the winners get 6 points
  each, the losers 4).
- **Ground truth:** points won in the test season. A secondary check uses the career ladder: points
  before the season (a recorded tally, never a model input) plus test-season points.
- **Models:** the top three Task 2 models by test score error for both teams. All are 14-class
  models trained on class log loss, with 5 seeds whose class probabilities are averaged.
  - Player–set R-GCN with NTRP + weather (Task 2 score error 1.2120 games)
  - Player-graph GraphSAGE, sum decoder (1.2125)
  - Player–set R-GCN, base features (1.2127)
- **Predicted points:** a player's expected games in each set, Σ P(score) × the games their side wins
  with that score, summed over their test sets.
  - No actual set lengths are used.
  - Each set's prediction uses only results from earlier dates.
- **Held-out players:** 5 draws of 10 players from the 56 test-season players with 5+ test sets, 2
  from each fifth of the career ladder (37 different players in total). The draws are the same for all
  three models.
- **Hold-out:**
  - Before the test season, each held-out player's appearances use a "ghost" ID. A ghost never
    accumulates history and has no graph edges, so the model never sees anything about the player.
  - Their sets stay in the data, so partners and opponents keep their history.
  - Those sets get the ignored label in the cross-entropy and are left out of the validation log loss
    that chooses the epoch. That is 1,047–1,143 of 2,394 training sets and 348–375 of 723 validation
    sets, depending on the draw.
  - Each model is retrained from scratch for each draw: 15 retrainings.
  - In the test season the held-out players appear under their own IDs with no history and build it
    up week by week, like newcomers.
- **Reference rows:**
  - The same models trained normally, with the players' full history (the Task 2 models).
  - Ranking by sets played alone: every set is worth the training seasons' average points per player
    per set.

## Results

Mean ± standard deviation over the 5 draws. ρ is Spearman rank correlation: higher is better. Rank and
points errors are mean absolute errors over the held-out players: lower is better.

| Model | Training | ρ, points (10 held-out) | ρ, points per set (10 held-out) | Rank error of held-out players (of 63) | Points error, held-out | Career rank error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Player–set R-GCN, + NTRP + weather | **players held out** | 0.944 ± 0.035 | 0.811 ± 0.055 | **3.1 ± 0.6** | **10.1 ± 1.1** | 0.7 ± 0.2 |
| | full history | 0.954 ± 0.034 | 0.845 ± 0.073 | 2.4 ± 0.2 | 7.3 ± 1.2 | 0.7 ± 0.2 |
| Player-graph GraphSAGE, sum decoder | **players held out** | **0.956 ± 0.020** | **0.876 ± 0.070** | 3.2 ± 0.9 | 10.6 ± 1.6 | 0.7 ± 0.2 |
| | full history | 0.973 ± 0.014 | 0.838 ± 0.077 | 2.3 ± 0.2 | 6.1 ± 0.8 | 0.6 ± 0.1 |
| Player–set R-GCN, base features | **players held out** | 0.947 ± 0.025 | 0.828 ± 0.088 | 3.3 ± 0.4 | 10.3 ± 1.0 | 0.8 ± 0.1 |
| | full history | 0.954 ± 0.034 | 0.838 ± 0.073 | 2.6 ± 0.3 | 7.3 ± 1.4 | 0.6 ± 0.2 |
| Sets played only (attendance) | — | 0.882 ± 0.035 | — | 4.9 ± 0.7 | 14.5 ± 1.3 | 1.1 ± 0.2 |

Bold marks the best held-out value in each column. The held-out players won 136 points on average in
the test season (48–229) over 29 sets, so an error of 10 points is about 8%. Per-draw values and the
held-out players are in `reports/ranking_tables.md`.

## What it shows

1. **Total points are mostly attendance.** Ranking by sets played alone gets ρ 0.88 and places
   held-out players within 4.9 ranks. The models add 0.06–0.07 of ρ and bring the rank error down to
   3.1–3.3.
2. **Holding players out costs little.**
   - **Rank error** rises by 0.6–1.0 places, and **points error** by 3–4.5 points per player.
   - **ρ on points** drops by at most 0.02.
   - **Points per set,** which removes attendance, moves by less than its spread across draws
     (± 0.06–0.09): −0.03 for the player–set R-GCN + NTRP + weather, −0.01 for the base player–set
     R-GCN, and +0.04 for the player-graph GraphSAGE. The GraphSAGE gain is noise, not a real benefit
     of holding players out: in draws 1 and 4 its full-history per-set ρ is unusually low (0.78, 0.75).

   The models do not need to have seen a specific player in training to rank them well.
3. **The three models are indistinguishable.** Their held-out results differ by less than the spread
   across draws (± 0.02–0.04 in ρ, ± 0.4–0.9 ranks). Each is nominally best on something: the
   player–set R-GCN + NTRP + weather on rank and points error, the player-graph GraphSAGE on both ρ
   columns.
4. **The career ladder is not informative here.** Points from earlier seasons (160–1,425 per player)
   fix most of the career ranking, so every method's career rank error is under 1.1 places.

## Caveats

- **Small, noisy groups.** With 10 players per draw, one correlation varies a lot: per-set ρ ranges
  from 0.69 to 0.95 across draws and models. The averages and the rank errors are the numbers to rely on.
- **Less training signal.** Each held-out model trains on about half the usual signal, because sets with
  a held-out player are left out of the loss. The gap to the full-history models therefore mixes two
  effects: no history for these players, and less training data. The gap is small either way.
- **Epoch cap.** 2 of the 25 player-graph GraphSAGE retrainings chose the last allowed epoch (60), so
  longer training might help them slightly. The cap matches Task 1. The player–set runs chose epochs
  14–46 of 200.
- **Not a pre-season forecast.** Predicted points use which sets each player actually played (their
  attendance and partners), though not the set lengths.
- **One test season,** with no official awards: points are games won in sets, as defined above.
- **Earlier versions.**
  - The first used the share-of-games R-GCN and actual set lengths. Its outputs are in
    `artifacts/ranking/draw_*` and are no longer reported.
  - The second used the top three Task 2 models by team A's error alone: the player-graph R-GCN (sum
    and mean decoders) and the base player–set R-GCN. Its held-out results were ρ 0.94–0.95 on points,
    0.81–0.84 per set, and rank error 3.3 for all three. Its summary is kept in
    `artifacts/ranking/summary_team_a_top3.json` and `ranking_tables_team_a_top3.md`, and the runs in
    `artifacts/ranking/pg_rgcn_{sum,mean}/`.

## Reproduce

```bash
.venv/bin/python -m utcgnn ranking run --models ps_rgcn_nw pg_sage_sum ps_rgcn [--draw N]   # all 5 draws in parallel: ~10 min on 18 CPU cores
.venv/bin/python -m utcgnn ranking report --models ps_rgcn_nw pg_sage_sum ps_rgcn           # artifacts/ranking/summary.json, reports/ranking_tables.md
```

Code: `utcgnn/ranking.py` (model choices in `ranking.MODELS`). Optional `frozen` and `val_mask` hooks
are in `utcgnn/data.py` (`FrozenHistory`), `utcgnn/experiment.py`, `utcgnn/hetero_data.py` and
`utcgnn/hetero_experiment.py`. They are off by default, and Tasks 1–3 reproduce unchanged. Tests:
`tests/test_ranking.py`.
