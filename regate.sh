#!/bin/bash
# PREREG Amendment 7, point 6: the gate re-run on gemma3_v5 with the loop guard,
# nothing else changed. On a pod with the global volume, from the repo folder:
#   bash regate.sh
# Saves to /workspace-global/results/regate, then the pod deletes itself
# (never if the volume is missing or the copy fails).

set -euo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
SAVE_DIR="$VOLUME/results/regate"
NAME=gemma3_v5_guard
mkdir -p logs runs/$NAME

if ! { [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null; }; then
    echo "FAILED: $VOLUME is not the mounted volume. Stopping, pod kept."
    exit 1
fi
exec > >(tee logs/regate.out) 2>&1

save_and_delete_pod() {
    STATUS=$?
    if ! { [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null; }; then
        echo "VOLUME NOT MOUNTED: the pod is NOT deleted"
        exit 1
    fi
    echo "=== Saving to $SAVE_DIR (exit status $STATUS) ==="
    mkdir -p "$SAVE_DIR/runs/$NAME"
    if cp -r logs "$SAVE_DIR/"; then
        cp runs/$NAME/*.json runs/$NAME/*.jsonl "$SAVE_DIR/runs/$NAME/" 2>/dev/null || true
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
mkdir -p runs/gemma3_v5
cp "$VOLUME/results/correction/runs/gemma3_v5/"*.jsonl runs/gemma3_v5/
cp "$VOLUME/results/correction/runs/gemma3_v5/lora.pt" runs/$NAME/lora.pt
sha256sum runs/$NAME/lora.pt

echo "=== 1. The same gate games, with the loop guard ==="
for DAY in 0 2 4 5 10; do
    START=$(date +%s)
    python -u eval_agent.py --run-name $NAME --day $DAY --episodes 16 | tail -4
    echo "day $DAY took $(( $(date +%s) - START )) s"
done

echo "=== 2. Games where the guard never fired match the correction round's games ==="
python compare_logs.py runs/gemma3_v5 runs/$NAME | tee logs/compare_logs.out
grep -q "RESULT: PASS" logs/compare_logs.out || echo "WARNING: the identity check failed; report it with the gate"

echo "=== 3. Probes and the gate report ==="
python -u probes.py --run-name $NAME | tail -12
python report.py $NAME
echo "REGATE FINISHED"
