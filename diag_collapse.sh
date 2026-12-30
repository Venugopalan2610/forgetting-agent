#!/bin/bash
# The skill-collapse diagnostic of Amendment 13 (development seed 0 only; nothing
# here enters a confirmatory test). On a RunPod pod with the global volume, from
# the repo folder with data/ from phase0_pkg.tgz:
#   bash diag_collapse.sh
# Three settings, each from the day-0 agent: naive-best and naive-random for 3
# nights each, plus a second batch order of naive-best's night 1. Each night:
# play, train, then the test on the 8 fixed day-0 worlds only (no score part).
#   S3: 250 batches a night at constant 2e-4, typed-code repeats 12 / 24
#   S1: rehearsal rows only (4 per batch), 1,000 batches at constant 2e-4, no play
#       (one arm; its night-1 replicate changes only the batch order)
#   S2: pilot 2's mix, 1,000 batches at constant 5e-5
# Results go to results/diag_collapse on the volume. A part whose result file
# already exists is skipped, so a replacement pod resumes. The pod deletes itself
# at the end, never if the volume is missing.

set -uo pipefail
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
DAY0="$VOLUME/results/correction/runs/gemma3_v5/lora.pt"
PINNED="transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0"
STORE="$VOLUME/results/diag_collapse"
POD_LOGS="$STORE/pods/$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-local}"
TAGS="_s3 _s3r _s1 _s1r _s2 _s2r"

volume_ok() {
    [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null
}
if ! volume_ok; then
    echo "FAILED: $VOLUME is not the mounted volume. Stopping, pod kept."
    exit 1
fi
mkdir -p logs runs data "$POD_LOGS"
for T in $TAGS; do
    mkdir -p "$STORE/runs/exp0$T" "$STORE/data/exp0$T"
    rm -rf "runs/exp0$T" "data/exp0$T"
    ln -s "$STORE/runs/exp0$T" "runs/exp0$T"
    ln -s "$STORE/data/exp0$T" "data/exp0$T"
done
exec > >(tee "$POD_LOGS/diag.out") 2>&1

finish() {
    STATUS=$?
    if ! volume_ok; then
        echo "VOLUME NOT MOUNTED: the pod is NOT deleted"
        exit 1
    fi
    cp -r logs "$POD_LOGS/" 2>/dev/null
    echo "exit status $STATUS, finished $(date -u)" > "$POD_LOGS/DONE"
    sync
    if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
        echo "deleting pod $RUNPOD_POD_ID"
        curl -s -X DELETE "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"
    fi
}
trap finish EXIT

echo "=== Versions and host ==="
git log --oneline -1
pip install -q $PINNED
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
test -f "$DAY0" || { echo "FAILED: day-0 agent not found"; exit 1; }
SCRUBBED_SHA=a2c28ca84dfc2b5784dae89a7498d4d00931d6fe568f429f6a58831d0b61e413
REHEARSAL_SHA=d94e9efe278dd9b09393c640194502419ddcbceff007d3418644eca1c206bcce
[[ "$(sha256sum data/scrubbed_skill_train.jsonl | cut -d' ' -f1)" == "$SCRUBBED_SHA" ]] || { echo "FAILED: scrubbed set"; exit 1; }
python make_rehearsal.py
[[ "$(sha256sum data/rehearsal_skill_train.jsonl | cut -d' ' -f1)" == "$REHEARSAL_SHA" ]] || { echo "FAILED: rehearsal set"; exit 1; }

part() {   # tag selection day part [extra args]
    local TAG=$1 SEL=$2 DAY=$3 PART=$4
    shift 4
    local OUT="runs/exp0$TAG/naive_$SEL/day$DAY/$PART.json"
    if [[ -f "$OUT" ]]; then
        echo "$TAG $SEL day $DAY $PART: already done"
        return 0
    fi
    local START=$(date +%s)
    if ! python -u night.py --rule naive --selection "$SEL" --day "$DAY" --part "$PART" --seed 0 \
            --day0-agent "$DAY0" --tag "$TAG" "$@" < /dev/null > "logs/${TAG}_${SEL}_day${DAY}_$PART.log" 2>&1; then
        echo "FAILED: $TAG $SEL day $DAY $PART (log kept)"
        cp "logs/${TAG}_${SEL}_day${DAY}_$PART.log" "$POD_LOGS/"
        exit 1
    fi
    echo "$TAG $SEL day $DAY $PART: done in $(( $(date +%s) - START )) s"
    [[ "$PART" == "test" ]] && grep -o "day0 retention: .*" "logs/${TAG}_${SEL}_day${DAY}_$PART.log"
    return 0
}

# A setting: nights 1-3 for best and random, then night 1 of best again with a
# different batch order (reusing that night's games).
setting() {   # tag selections... -- train args
    local TAG=$1
    shift
    local SELS=()
    while [[ "$1" != "--" ]]; do SELS+=("$1"); shift; done
    shift
    for SEL in "${SELS[@]}"; do
        for DAY in 1 2 3; do
            if [[ "$PLAY" == "1" ]]; then part "$TAG" "$SEL" "$DAY" play; fi
            part "$TAG" "$SEL" "$DAY" train "$@"
            part "$TAG" "$SEL" "$DAY" test --day0-worlds-only
        done
    done
    local DATA_TAG=$TAG
    [[ "$PLAY" == "1" ]] || DATA_TAG=""
    part "${TAG}r" best 1 train --data-tag "$DATA_TAG" --stream-seed-suffix -replicate "$@"
    part "${TAG}r" best 1 test --day0-worlds-only
}

echo "=== S3: 250 batches at 2e-4 ==="
PLAY=1 setting _s3 best random -- --batches 250 --vault-repeats 12 24
echo "=== S1: rehearsal only at 2e-4 ==="
PLAY=0 setting _s1 best -- --rehearsal-per-batch 4
echo "=== S2: 5e-5 ==="
PLAY=1 setting _s2 best random -- --lr 5e-5
echo "DIAGNOSTIC FINISHED"
