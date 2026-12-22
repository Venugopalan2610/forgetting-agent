#!/bin/bash
# Week 2: record the solver's games, train FunctionGemma to imitate them,
# and compare the untrained and trained model playing day 0.
#
# Run the quick checks first (see README), then start this with:
#   caffeinate -dims bash run_week2.sh
# Progress goes to runs/*.out; "runs/week2_done.txt" appears at the end.

mkdir -p runs
set -e

echo "$(date +%H:%M) recording demos"
python record_demos.py 0 > runs/record_demos.out 2>&1

echo "$(date +%H:%M) untrained model plays"
python eval_agent.py --base --day 0 --episodes 8 > runs/eval_untrained.out 2>&1

echo "$(date +%H:%M) imitation training"
python train_bc.py --day 0 > runs/train_bc_day0.out 2>&1

echo "$(date +%H:%M) trained model plays"
python eval_agent.py --run-name bc_day0 --day 0 --episodes 8 > runs/eval_bc_day0.out 2>&1

echo "done $(date +%H:%M)" > runs/week2_done.txt
