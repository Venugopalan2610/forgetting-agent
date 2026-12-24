#!/bin/bash
# Smoke test for the Gemma 3 1B port. Plumbing only: no results.
# Run on the Mac, in the project folder, with the py313 venv active:
#   bash smoke_gemma3.sh 2>&1 | tee runs/smoke_gemma3.out
set -e


export AGENT_MODEL=gemma3-1b


echo "=== Gemma 3 1B: tiny training run (40 examples, 10 batches) ==="
python -u train_bc.py --run-name smoke_gemma3 --data data/curated_v4_train.jsonl --limit 40 --validation-limit 16 --lr 2.5e-4 --cosine

echo "=== Gemma 3 1B: two short games on day 0 ==="
python -u eval_agent.py --run-name smoke_gemma3 --day 0 --episodes 2 --suffix _smoke | tail -12

echo "SMOKE TEST FINISHED"
