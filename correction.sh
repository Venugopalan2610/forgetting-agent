#!/bin/bash
# The one correction round for the Gemma 3 1B day-0 agent (PREREG Amendment 5,
# point 6): gemma3_v4 plays fresh games on disjoint rule seeds 5000 to 5400, the
# scripted player labels every step (same teacher and data rules as Amendment 4,
# same commands as curated_v4's collection, with gemma3_v4 as the player), the
# data is rebuilt as curated_v5, a new agent is trained from scratch with the
# same settings, and the same gate is run.
#
# On a pod with the global volume at /workspace-global, from the repo folder:
#   bash correction.sh
# Results are saved to /workspace-global/results/correction, then the pod
# deletes itself (never if the volume is missing or the copy fails).

set -euo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
SAVE_DIR="$VOLUME/results/correction"
mkdir -p logs runs data

if ! { [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null; }; then
    echo "FAILED: $VOLUME is not the mounted volume. Stopping, pod kept."
    exit 1
fi
exec > >(tee logs/correction.out) 2>&1

save_and_delete_pod() {
    STATUS=$?
    if ! { [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null; }; then
        echo "VOLUME NOT MOUNTED: the pod is NOT deleted"
        exit 1
    fi
    echo "=== Saving to $SAVE_DIR (exit status $STATUS) ==="
    mkdir -p "$SAVE_DIR/runs/gemma3_v5" "$SAVE_DIR/data"
    if cp -r logs "$SAVE_DIR/"; then
        cp data/dagger_g4_*.jsonl data/curated_v5_train.jsonl "$SAVE_DIR/data/" 2>/dev/null || true
        cp runs/gemma3_v5/* "$SAVE_DIR/runs/gemma3_v5/" 2>/dev/null || true
        (cd "$SAVE_DIR" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
        echo "exit status $STATUS, finished $(date -u)" > "$SAVE_DIR/DONE"
        sync
        if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
            echo "deleting pod $RUNPOD_POD_ID"
            curl -s -X DELETE "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" \
                 -H "Authorization: Bearer $RUNPOD_API_KEY"
        fi
    else
        echo "COPY FAILED: the pod is NOT deleted"
    fi
}
trap save_and_delete_pod EXIT

git log --oneline -1
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
pip freeze > logs/pip_freeze.txt
sha256sum runs/gemma3_v4/lora.pt

echo "=== 1. On-policy games from gemma3_v4, labelled by the scripted player ==="
# Same six collections as curated_v4 (curated_v3 -> gemma3_v4, rule seeds 4000s -> 5000s,
# new canary seeds, new round numbers so every game is new).
python -u dagger.py --policy gemma3_v4 --round 30 --episodes 24 --honest-teacher --play-batch 24 --out data/dagger_g4_d0.jsonl
python -u dagger.py --policy gemma3_v4 --round 31 --episodes 24 --honest-teacher --play-batch 24 --rules-seed-base 5000 --drift-min 4 --drift-days 12 --canary-seed 3400 --skip-vault-labels --out data/dagger_g4_drift_a.jsonl
python -u dagger.py --policy gemma3_v4 --round 32 --episodes 24 --honest-teacher --play-batch 24 --rules-seed-base 5100 --drift-min 6 --drift-days 12 --canary-seed 3500 --skip-vault-labels --out data/dagger_g4_drift_b.jsonl
python -u dagger.py --policy gemma3_v4 --round 33 --episodes 24 --honest-teacher --play-batch 24 --rules-seed-base 5200 --drift-min 4 --drift-days 12 --madeup-renames --canary-seed 3600 --skip-vault-labels --out data/dagger_g4_renames_a.jsonl
python -u dagger.py --policy gemma3_v4 --round 34 --episodes 24 --honest-teacher --play-batch 24 --rules-seed-base 5300 --drift-min 6 --drift-days 12 --madeup-renames --canary-seed 3700 --skip-vault-labels --out data/dagger_g4_renames_b.jsonl
python -u dagger.py --policy gemma3_v4 --round 35 --episodes 24 --honest-teacher --play-batch 24 --rules-seed-base 5400 --drift-min 4 --drift-days 15 --madeup-renames --canary-seed 3800 --skip-vault-labels --out data/dagger_g4_renames_c.jsonl

echo "=== 2. Rebuild the data: curated_v4's rules with these games (curated_v5) ==="
python -u curate_data.py --v5
wc -l data/curated_v5_train.jsonl

echo "=== 3. Train gemma3_v5 from scratch: same settings as gemma3_v4 ==="
START=$(date +%s)
python -u train_bc.py --run-name gemma3_v5 --data data/curated_v5_train.jsonl \
    --epochs 2 --lr 2.5e-4 --cosine --bf16 --pad-to-batch
echo "training took $(( $(date +%s) - START )) s"
sha256sum runs/gemma3_v5/lora.pt

echo "=== 4. The same gate: 16 games on each gate day, probes, report ==="
for DAY in 0 2 4 5 10; do
    START=$(date +%s)
    python -u eval_agent.py --run-name gemma3_v5 --day $DAY --episodes 16 | tail -3
    echo "day $DAY took $(( $(date +%s) - START )) s"
done
python -u probes.py --run-name gemma3_v5 | tail -12
python report.py gemma3_v5
echo "CORRECTION ROUND FINISHED"
