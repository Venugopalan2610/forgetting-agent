#!/bin/bash
# The first pod before Phase 1 (Amendment 8): Phase 1's start-up checks, speed at
# 1, 2 and 4 runs side by side, the Stage-2 gate, and the night.py smoke test.
# On a pod with the global volume, from the repo folder (data/ from phase0_pkg.tgz):
#   bash firstpod.sh
# Every part runs even if an earlier one fails; each prints its own PASS/FAIL.
# Saves to /workspace-global/results/firstpod/<time>-<pod>, then the pod deletes
# itself (never if the volume is missing or the copy fails).

set -uo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
VOLUME=/workspace-global
DAY0="$VOLUME/results/correction/runs/gemma3_v5/lora.pt"
PINNED="transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0"
PHASE0_NK_SHA=76345d8298c04c795004711afa4bd0c4130183e4ec0e8c8934d32d42944b66fb
SPEED_BATCHES=200
mkdir -p logs runs plans

volume_ok() {
    [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null
}
if ! volume_ok; then
    echo "FAILED: $VOLUME is not the mounted volume. Stopping, pod kept."
    exit 1
fi
exec > >(tee logs/firstpod.out) 2>&1

save_and_delete_pod() {
    STATUS=$?
    if ! volume_ok; then
        echo "VOLUME NOT MOUNTED: the pod is NOT deleted"
        exit 1
    fi
    DEST="$VOLUME/results/firstpod/$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-local}"
    echo "=== Saving to $DEST (exit status $STATUS) ==="
    mkdir -p "$DEST"
    if cp -r logs plans "$DEST/"; then
        mkdir -p "$DEST/runs"
        cp -r runs/phase1_speed* runs/exp0* runs/p0_nk_here "$DEST/runs/" 2>/dev/null || true
        (cd "$DEST" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
        echo "exit status $STATUS, finished $(date -u)" > "$DEST/DONE"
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

echo "=== 0. Versions and host ==="
git log --oneline -1
pip install -q $PINNED
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
pip freeze > logs/pip_freeze.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "host: ${RUNPOD_DC_ID:-?} pod ${RUNPOD_POD_ID:-?}"
test -f "$DAY0" || { echo "FAILED: day-0 agent not found at $DAY0"; exit 1; }
sha256sum "$DAY0"

echo "=== 1. Cached scoring gives the same numbers as uncached ==="
python -u check_score_cache.py "$DAY0" | tee logs/check_score_cache.out

echo "=== 2. Same weights on this host as on the Phase 0 host ==="
python -u train_bc.py --run-name p0_nk_here --data data/scrubbed_skill_train.jsonl \
    --limit 2000 --validation-limit 32 --lr 2.5e-4 --cosine --bf16 --pad-to-batch
HERE=$(sha256sum runs/p0_nk_here/lora.pt | cut -d' ' -f1)
echo "file hash here: $HERE"
echo "Phase 0 hash:   $PHASE0_NK_SHA"
python tensor_hash.py runs/p0_nk_here/lora.pt
if [[ "$HERE" == "$PHASE0_NK_SHA" ]]; then echo "CROSS-HOST: PASS (identical file)"; else echo "CROSS-HOST: file differs; compare tensor hashes"; fi

echo "=== 3. Plans for all three regimes ==="
for REGIME in scrubbed competitive spaced; do
    python -u make_phase1_plan.py --seed 101 --regime $REGIME --out plans/s101_$REGIME.json
done

echo "=== 4. Speed: $SPEED_BATCHES batches, 1, 2 and 4 runs side by side ==="
for N in 1 2 4; do
    START=$(date +%s)
    PIDS=""
    for i in $(seq 1 $N); do
        python -u pulse_chase.py --plan plans/s101_competitive.json --day0 "$DAY0" --lr 2e-4 \
            --out runs/phase1_speed_n${N}_$i --smoke $SPEED_BATCHES > logs/speed_n${N}_$i.log 2>&1 &
        PIDS="$PIDS $!"
    done
    # Wait for these runs only (a bare wait would also wait for the log's tee).
    wait $PIDS
    SECONDS_TAKEN=$(( $(date +%s) - START ))
    echo "SPEED: $N side by side, $SPEED_BATCHES batches each, $SECONDS_TAKEN s wall"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
done
# Same plan, same seed: every side-by-side copy must give the same weights.
for f in runs/phase1_speed_n*/lora_final.pt; do echo "$f $(python tensor_hash.py "$f")"; done

echo "=== 5. Stage-2 gate (Design A screens) ==="
KEEP_POD=1 bash stage2.sh > logs/stage2_wrapper.out 2>&1
echo "stage2.sh exit $?"
grep -E "PASS|FAIL|STAGE-2" logs/stage2_wrapper.out | tail -20

echo "=== 6. night.py smoke test (seed 0) ==="
START=$(date +%s)
bash smoke_night.sh "$DAY0" > logs/smoke_night.out 2>&1
echo "smoke_night.sh exit $? in $(( $(date +%s) - START )) s"
tail -3 logs/smoke_night.out
python smoke_night_checks.py | tee logs/smoke_night_checks.out
echo "FIRST POD FINISHED"
