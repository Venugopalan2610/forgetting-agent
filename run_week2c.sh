#!/bin/bash
# Week 2, fourth attempt: no walking echo in the observation, and noisy teacher
# demos (20% random moves, labels always the teacher's action).
# About 1 hour 45 minutes on the MacBook Air.
#   caffeinate -dims bash run_week2c.sh
# runs/week2c_done.txt appears at the end.

set -e
mkdir -p runs
stamp=$(date +%m%d_%H%M)
for run in bc_day0 dagger_r1 dagger_r2; do
    if [ -d runs/$run ]; then
        mv runs/$run runs/old_${stamp}_$run
    fi
done

echo "$(date +%H:%M) recording demos (noisy teacher)"
python record_demos.py 0 > runs/record_demos.out 2>&1

echo "$(date +%H:%M) imitation training"
python train_bc.py --day 0 > runs/train_bc_day0.out 2>&1

echo "$(date +%H:%M) trained model plays"
python eval_agent.py --run-name bc_day0 --day 0 --episodes 8 > runs/eval_bc_day0.out 2>&1

python summarize.py > runs/summary.txt
echo "done $(date +%H:%M)" > runs/week2c_done.txt
