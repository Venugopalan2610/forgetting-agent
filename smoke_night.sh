#!/bin/bash
# GPU smoke test of night.py before Phase 2 (Amendment 8; Gemini review 2).
# Held-out development seed 0, 40 training batches, 32 references: plumbing only,
# no result from it is used. From the repo folder on a pod, after correction.sh's
# gemma3_v5 is on the volume:
#   bash smoke_night.sh /workspace-global/results/correction/runs/gemma3_v5/lora.pt
# Then: python smoke_night_checks.py

set -euo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DAY0="$1"
COMMON="--seed 0 --batches 40 --references 32 --day0-agent $DAY0"

python -u night.py --rule raw --selection best --day 0 --part test $COMMON
python -u night.py --rule raw --selection best --day 0 --part score $COMMON
for DAY in 1 2; do
    for SEL in best random; do
        for PART in play train test score; do
            python -u night.py --rule raw --selection $SEL --day $DAY --part $PART $COMMON
        done
    done
done
# Determinism: day 1's training again, into another folder, from the same play data.
python -u night.py --rule raw --selection best --day 1 --part train --tag _det --data-tag "" $COMMON
# Day 3: day 2 is never replayed, so no day-2 code may appear in its batches.
python -u night.py --rule raw --selection best --day 3 --part play $COMMON
python -u night.py --rule raw --selection best --day 3 --part train $COMMON
echo "SMOKE RUNS FINISHED"
