#!/bin/bash
# Runs agent nights (play, train, test, score) for one seed on a RunPod pod with the
# global volume (Amendment 9). Used by the seed-0 pilot and by Phase 2:
#   bash agent_runner.sh <seed> <last day> <name> <arm> [<arm> ...]
#   e.g. bash agent_runner.sh 0 5 pilot naive_best naive_random raw_best raw_random
#        bash agent_runner.sh 1 15 phase2 naive_best naive_random raw_best raw_random \
#             gist_best gist_random masked_best masked_random
#
# Run it from the repo folder with data/ from phase0_pkg.tgz, as phase1.sh.
# This seed's runs/ and data/ folders live on the volume (results/<name>), so
# every finished part is kept even if the pod dies. An arm-night is finished when
# its DONE file exists (written after its score part, with the hashes of its
# adapter and play data). A replacement pod skips finished arm-nights and redoes
# an unfinished one from its play part. Day 0 (test and score) runs once per
# seed, in the raw_best folder; it is the same agent for every arm.
# Order: on day d the arms run in the order given, starting at position
# (d - 1) % (number of arms) (Amendment 8, section 4).
# Extra environment: RUNNER_FP32_PARITY=1 adds the pilot's fp32 parity night
# (raw_best day 1 retrained without bf16, tag _fp32) once day 1 is finished.

set -uo pipefail
SEED="$1"
LAST_DAY="$2"
NAME="$3"
shift 3
ARMS=("$@")
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
DAY0="$VOLUME/results/correction/runs/gemma3_v5/lora.pt"
PINNED="transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0"
STORE="$VOLUME/results/$NAME/exp$SEED"
POD_LOGS="$VOLUME/results/$NAME/pods/$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-local}"

volume_ok() {
    [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null
}
if ! volume_ok; then
    echo "FAILED: $VOLUME is not the mounted volume. Stopping, pod kept."
    exit 1
fi
mkdir -p logs runs data "$STORE/runs/exp$SEED" "$STORE/runs/exp${SEED}_fp32" "$STORE/data/exp$SEED" "$POD_LOGS"
# Only this seed's folders point at the volume; data/ keeps the packaged day-0 files.
for LINK in "runs/exp$SEED" "runs/exp${SEED}_fp32" "data/exp$SEED"; do
    rm -rf "$LINK"
    ln -s "$STORE/$LINK" "$LINK"
done
exec > >(tee "$POD_LOGS/runner.out") 2>&1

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
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
pip freeze > logs/pip_freeze.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "seed $SEED, days 0..$LAST_DAY, arms ${ARMS[*]}, store $STORE"
test -f "$DAY0" || { echo "FAILED: day-0 agent not found"; exit 1; }

sha256sum "$DAY0"
echo "=== Cached scoring check (must pass) ==="
python -u check_score_cache.py "$DAY0" | tee logs/check_score_cache.out
grep -q "RESULT: PASS" logs/check_score_cache.out || { echo "FAILED: cached scoring check"; exit 1; }

echo "=== Same weights on this host as on the Phase 0 host (reported, Amendment 8 6.3) ==="
PHASE0_NK_SHA=76345d8298c04c795004711afa4bd0c4130183e4ec0e8c8934d32d42944b66fb
rm -rf runs/p0_nk_here
python -u train_bc.py --run-name p0_nk_here --data data/scrubbed_skill_train.jsonl \
    --limit 2000 --validation-limit 32 --lr 2.5e-4 --cosine --bf16 --pad-to-batch > logs/cross_host.log 2>&1 \
    && test -f runs/p0_nk_here/lora.pt || { echo "FAILED: the cross-host training did not run (log kept)"; cp logs/cross_host.log "$POD_LOGS/"; exit 1; }
HERE=$(sha256sum runs/p0_nk_here/lora.pt | cut -d' ' -f1)
python tensor_hash.py runs/p0_nk_here/lora.pt
if [[ "$HERE" == "$PHASE0_NK_SHA" ]]; then echo "CROSS-HOST: PASS (identical file)"; else echo "CROSS-HOST: DIFFERS ($HERE)"; fi

run_part() {   # rule selection day part [extra args]
    local RULE=$1 SEL=$2 DAY=$3 PART=$4
    shift 4
    python -u night.py --rule "$RULE" --selection "$SEL" --day "$DAY" --part "$PART" --seed "$SEED" \
        --day0-agent "$DAY0" "$@" < /dev/null
}

# Day 0, once per seed.
D0="runs/exp$SEED/raw_best/day0"
if [[ -f "$D0/DONE" ]]; then
    echo "day 0: already done"
else
    rm -rf "$D0"
    run_part raw best 0 test && run_part raw best 0 score || { echo "FAILED: day 0"; exit 1; }
    (cd "$D0" && sha256sum test.json score.json > DONE)
    echo "day 0: done"
fi

N=${#ARMS[@]}
for DAY in $(seq 1 "$LAST_DAY"); do
    for J in $(seq 0 $((N - 1))); do
        ARM=${ARMS[$(( (DAY - 1 + J) % N ))]}
        RULE=${ARM%_*}
        SEL=${ARM#*_}
        FOLDER="runs/exp$SEED/$ARM/day$DAY"
        if [[ -f "$FOLDER/DONE" ]]; then
            echo "$ARM day $DAY: already done"
            continue
        fi
        if [[ "$DAY" -gt 1 && ! -f "runs/exp$SEED/$ARM/day$((DAY - 1))/DONE" ]]; then
            echo "FAILED: $ARM day $((DAY - 1)) is not done, so day $DAY cannot start"
            exit 1
        fi
        rm -rf "$FOLDER" "data/exp$SEED/$ARM/day$DAY.jsonl"
        START=$(date +%s)
        for PART in play train test score; do
            if ! run_part "$RULE" "$SEL" "$DAY" "$PART" > "logs/${ARM}_day${DAY}_$PART.log" 2>&1; then
                echo "FAILED: $ARM day $DAY $PART (log kept)"
                cp "logs/${ARM}_day${DAY}_$PART.log" "$POD_LOGS/" 2>/dev/null
                exit 1
            fi
        done
        (cd "$FOLDER" && sha256sum lora.pt play.json train.json test.json score.json batches.jsonl \
            "$STORE/data/exp$SEED/$ARM/day$DAY.jsonl" > DONE)
        sync
        echo "$ARM day $DAY: done in $(( $(date +%s) - START )) s"
    done
    if [[ "$DAY" == "1" && "${RUNNER_FP32_PARITY:-0}" == "1" ]]; then
        P="runs/exp${SEED}_fp32/raw_best/day1"
        if [[ -f "$P/DONE" ]]; then
            echo "fp32 parity night: already done"
        else
            # Clear inside the volume folder; the link itself must stay.
            rm -rf "$STORE/runs/exp${SEED}_fp32/raw_best"
            mkdir -p "$STORE/runs/exp${SEED}_fp32/raw_best"
            START=$(date +%s)
            run_part raw best 1 train --fp32-train --tag _fp32 --data-tag "" > logs/fp32_train.log 2>&1 \
              && run_part raw best 1 test --tag _fp32 --data-tag "" > logs/fp32_test.log 2>&1 \
              && run_part raw best 1 score --tag _fp32 --data-tag "" > logs/fp32_score.log 2>&1 \
              || { echo "FAILED: fp32 parity night"; exit 1; }
            (cd "$P" && sha256sum lora.pt train.json test.json score.json > DONE)
            echo "fp32 parity night: done in $(( $(date +%s) - START )) s"
        fi
    fi
done
echo "RUNNER FINISHED"
