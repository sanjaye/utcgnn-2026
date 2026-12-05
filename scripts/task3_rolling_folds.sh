#!/usr/bin/env bash
# Task 3 (cold start), approach A: retrain every Task 1 and Task 2 model on expanding-window
# season folds whose test seasons contain real new players. Each fold keeps the seasons up to
# and including its test season (--through-season); the season before it is validation.
# Outputs go to artifacts/task3/rolling/<test season>/<model>/; nothing is logged to
# reports/experiments.md and the Task 1/2 artifacts are not touched.
#
# Usage: scripts/task3_rolling_folds.sh [parallel jobs, default 8]
# Then:  python -m utcgnn task3 rolling
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${1:-8}
PY=${PY:-.venv/bin/python}
FOLDS=(2026-Jan-Jun 2025-Jul-Dec 2025-Jan-Jun 2024-Jul-Dec)
LOGS=artifacts/task3/rolling/logs
mkdir -p "$LOGS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore

jobs_list() {
  # Slowest first, so the queue finishes sooner.
  for kind in gat rgcn sage; do
    for s in "${FOLDS[@]}"; do
      o=artifacts/task3/rolling/$s
      echo "h_${kind}|$s|train-hetero --models $kind --no-log --output $o/hetero_$kind"
      echo "h_${kind}_ntrp_weather|$s|train-hetero --models $kind --extra-features --no-log --output $o/hetero_${kind}_ntrp_weather"
      echo "h_${kind}_score|$s|train-hetero --models $kind --task score --no-log --output $o/hetero_${kind}_score"
      echo "h_${kind}_ntrp_weather_score_class|$s|train-hetero --models $kind --task score-class --extra-features --no-log --output $o/hetero_${kind}_ntrp_weather_score_class"
      echo "h_${kind}_score_class|$s|train-hetero --models $kind --task score-class --no-log --output $o/hetero_${kind}_score_class"
    done
  done
  for s in "${FOLDS[@]}"; do
    o=artifacts/task3/rolling/$s
    echo "xgboost|$s|xgboost --no-log --output $o/xgboost"
    echo "xgboost_score|$s|xgboost --task score --no-log --output $o/xgboost_score"
    echo "score_baselines|$s|score-baselines --no-log --output $o/score_baselines"
    echo "score_class_baselines|$s|score-class-baselines --no-log --output $o/score_class_baselines"
    for dec in sum concat mean; do
      sfx=$([ $dec = sum ] && echo "" || echo "_$dec")
      echo "pg_score_$dec|$s|train --task score --decoder $dec --no-log --output $o/main${sfx}_score"
      echo "pg_score_class_$dec|$s|train --task score-class --decoder $dec --no-log --output $o/main${sfx}_score_class"
      for seed in 42 43 44 45 46; do
        echo "train_${dec}_seed$seed|$s|train --decoder $dec --seed $seed --no-log --output $o/train_${dec}_seed$seed"
      done
    done
  done
}

run_one() {
  IFS='|' read -r name season cmd <<< "$1"
  log="$LOGS/${season}_${name}.log"
  if grep -q '^exit=0' "$log" 2>/dev/null; then echo "skip $season $name"; return 0; fi
  start=$(date +%s)
  # shellcheck disable=SC2086
  if "$PY" -m utcgnn --through-season "$season" $cmd > "$log" 2>&1; then rc=0; else rc=$?; fi
  echo "exit=$rc secs=$(( $(date +%s) - start ))" >> "$log"
  echo "done $season $name exit=$rc"
}
export -f run_one
export PY LOGS

jobs_list | tr '\n' '\0' | xargs -0 -P "$JOBS" -I{} bash -c 'run_one "$1"' _ {}
echo ALL_DONE
