#!/bin/bash
# Rule smoke test before Phase 2 (Amendment 8, section 4): the night.py smoke test
# ran only the raw rule. This plays and trains days 1 and 2 (seed 0, best
# selection, 40 batches) for naive, gist and masked, with every training row
# dumped, then rule_smoke_checks.py checks what each rule replays and masks.
# Day 2 is the first night with replay (it replays day 1). No result is used.
#   bash rule_smoke.sh <day-0 lora.pt>

set -euo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export DUMP_TRAIN_ROWS=1
DAY0="$1"
COMMON="--seed 0 --batches 40 --references 32 --day0-agent $DAY0 --tag _rules"

for RULE in naive gist masked; do
    for DAY in 1 2; do
        for PART in play train; do
            python -u night.py --rule $RULE --selection best --day $DAY --part $PART $COMMON
        done
    done
done
echo "RULE SMOKE RUNS FINISHED"
