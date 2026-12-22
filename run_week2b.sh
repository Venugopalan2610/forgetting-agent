#!/bin/bash
# Week 2, second attempt: fully visible world + "Done so far" line, then two
# rounds of DAgger. About 3.5 hours on the MacBook Air.
#   caffeinate -dims bash run_week2b.sh
# Progress in runs/*.out; runs/week2b_done.txt appears at the end.

set -e
mkdir -p runs

# Keep earlier attempts for the record instead of overwriting them.
stamp=$(date +%m%d_%H%M)
for run in bc_day0 dagger_r1 dagger_r2; do
    if [ -d runs/$run ]; then
        mv runs/$run runs/old_${stamp}_$run
    fi
done

echo "$(date +%H:%M) recording demos"
python record_demos.py 0 > runs/record_demos.out 2>&1

echo "$(date +%H:%M) imitation training"
python train_bc.py --day 0 > runs/train_bc_day0.out 2>&1
python eval_agent.py --run-name bc_day0 --day 0 --episodes 8 > runs/eval_bc_day0.out 2>&1

policy=bc_day0
extra=""
for round in 1 2; do
    echo "$(date +%H:%M) DAgger round $round"
    python dagger.py --policy $policy --round $round --episodes 12 > runs/dagger_round$round.out 2>&1
    extra="$extra data/dagger_day0_round$round.jsonl"
    python train_bc.py --run-name dagger_r$round --init-from $policy --extra $extra --demo-sample 4000 \
        > runs/train_dagger_r$round.out 2>&1
    python eval_agent.py --run-name dagger_r$round --day 0 --episodes 8 > runs/eval_dagger_r$round.out 2>&1
    policy=dagger_r$round
done

python summarize.py > runs/summary.txt
echo "done $(date +%H:%M)" > runs/week2b_done.txt
