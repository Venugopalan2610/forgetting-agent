#!/bin/bash
# The note-wording pod (Amendment 8, note wording): choose the wording of the note
# on a visible vault by the fixed rule in choose_note_wording.py, then run the full
# Stage-2 gate with it, every check and threshold unchanged. On a pod with the
# global volume, from the repo folder:
#   bash notepod.sh
# Saves to /workspace-global/results/notepod/<time>-<pod> and
# /workspace-global/results/stage2_note<k>, then the pod deletes itself (never if
# the volume is missing or the copy fails).

set -uo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
DAY0="$VOLUME/results/correction/runs/gemma3_v5/lora.pt"
PINNED="transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0"
mkdir -p logs

volume_ok() {
    [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null
}
if ! volume_ok; then
    echo "FAILED: $VOLUME is not the mounted volume. Stopping, pod kept."
    exit 1
fi
exec > >(tee logs/notepod.out) 2>&1

save_and_delete_pod() {
    STATUS=$?
    if ! volume_ok; then
        echo "VOLUME NOT MOUNTED: the pod is NOT deleted"
        exit 1
    fi
    DEST="$VOLUME/results/notepod/$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-local}"
    echo "=== Saving to $DEST (exit status $STATUS) ==="
    mkdir -p "$DEST"
    if cp -r logs "$DEST/"; then
        (cd "$DEST" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
        echo "exit status $STATUS, finished $(date -u)" > "$DEST/DONE"
        sync
        if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
            echo "deleting pod $RUNPOD_POD_ID"
            curl -s -X DELETE "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" \
                 -H "Authorization: Bearer $RUNPOD_API_KEY"
        fi
    else
        echo "COPY FAILED: the pod is NOT deleted"
    fi
}
trap save_and_delete_pod EXIT

echo "=== 0. Versions and host ==="
git log --oneline -1
pip install -q $PINNED
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
sha256sum "$DAY0"

echo "=== 1. Cached scoring check (run on every pod) ==="
python -u check_score_cache.py "$DAY0" | tee logs/check_score_cache.out

echo "=== 2. Choose the note wording (fixed rule) ==="
python -u choose_note_wording.py "$DAY0" | tee logs/choose_note_wording.out
CHOSEN=$(grep '^CHOSEN:' logs/choose_note_wording.out | cut -d' ' -f2)
if [[ -z "$CHOSEN" ]]; then
    echo "FAILED: no wording chosen"
    exit 1
fi

echo "=== 3. Stage-2 gate with note wording $CHOSEN ==="
NOTE_WORDING=$CHOSEN NAME=gemma3_v5_stage2_note$CHOSEN SAVE_DIR="$VOLUME/results/stage2_note$CHOSEN" KEEP_POD=1 \
    bash stage2.sh > logs/stage2_wrapper.out 2>&1
echo "stage2.sh exit $?"
grep -E "ALL PASS|FAIL|visible vault|hidden merchant|STAGE-2" logs/stage2_wrapper.out | tail -20
echo "NOTE POD FINISHED"
