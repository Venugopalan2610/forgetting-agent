#!/bin/bash
# Phase 1 pulse-chase runs on a RunPod pod with the global volume at /workspace-global.
#
# On the Mac:  bash phase1.sh pack                -> phase1_pkg.tgz (code + background data)
# On the pod:  bash phase1.sh run runs.txt        -> every run listed, then save and delete the pod
#
# runs.txt has one run per line: <seed> <regime> <lr> [weight_decay]
#   1 scrubbed 2e-4
#   1 competitive 2e-4 0.0
#
# The pod first checks: the volume is really mounted, exact package versions,
# cached scoring = uncached scoring, and that a Phase 0 training run reproduces
# the same weights here as on the Phase 0 pod (different host).

set -euo pipefail
PART="${1:-help}"
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
SAVE_DIR="$VOLUME/results/phase1"
DAY0="$VOLUME/results/correction/runs/gemma3_v5/lora.pt"
# Exact versions from Phase 0 (logs/pip_freeze.txt), on runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404.
PINNED="transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0"
PHASE0_NK_SHA=76345d8298c04c795004711afa4bd0c4130183e4ec0e8c8934d32d42944b66fb

if [[ "$PART" == "pack" ]]; then
    python3 make_scrubbed.py
    TMP_DIR=$(mktemp -d)
    mkdir -p "$TMP_DIR/forgetting-agent/data"
    cp world.py agent_task.py solver.py train_bc.py scoring.py check_score_cache.py check_grammar_mask.py \
       make_phase1_plan.py pulse_chase.py tensor_hash.py phase1.sh "$TMP_DIR/forgetting-agent/"
    cp data/scrubbed_skill_train.jsonl data/demos_day0_validation.jsonl "$TMP_DIR/forgetting-agent/data/"
    tar czf phase1_pkg.tgz -C "$TMP_DIR" forgetting-agent
    ls -lh phase1_pkg.tgz
    sha256sum phase1_pkg.tgz 2>/dev/null || shasum -a 256 phase1_pkg.tgz
    exit 0
fi

if [[ "$PART" != "run" ]]; then
    sed -n 2,13p "$0"
    exit 0
fi

RUNS_FILE="$2"
mkdir -p logs runs plans
exec > >(tee logs/phase1.out) 2>&1

# Never write results anywhere but the real volume, and never delete the pod
# unless they are there.
volume_ok() {
    [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null
}

save_and_delete_pod() {
    STATUS=$?
    if ! volume_ok; then
        echo "VOLUME NOT MOUNTED: results stay on this pod, and the pod is NOT deleted"
        exit 1
    fi
    STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    DEST="$SAVE_DIR/$STAMP-${RUNPOD_POD_ID:-local}"
    echo "=== Saving to $DEST (exit status $STATUS) ==="
    mkdir -p "$DEST"
    if cp -r logs plans runs "$RUNS_FILE" "$DEST/"; then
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

if ! volume_ok; then
    echo "FAILED: $VOLUME is not the mounted volume (no VOLUME_MOUNTED marker). Stopping, pod kept."
    exit 1
fi
trap save_and_delete_pod EXIT

echo "=== 0. Exact package versions ==="
pip install -q $PINNED
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
pip freeze > logs/pip_freeze.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "host: ${RUNPOD_DC_ID:-?} pod ${RUNPOD_POD_ID:-?}"
test -f "$DAY0" || { echo "FAILED: day-0 agent not found at $DAY0"; exit 1; }
sha256sum "$DAY0"

echo "=== 1. Cached scoring gives the same numbers as uncached ==="
python -u check_score_cache.py "$DAY0" | tee logs/check_score_cache.out
grep -q "RESULT: PASS" logs/check_score_cache.out || { echo "FAILED: cached scoring check"; exit 1; }

echo "=== 2. Same weights on this host as on the Phase 0 host ==="
python -u train_bc.py --run-name p0_nk_here --data data/scrubbed_skill_train.jsonl \
    --limit 2000 --validation-limit 32 --lr 2.5e-4 --cosine --bf16 --pad-to-batch
HERE=$(sha256sum runs/p0_nk_here/lora.pt | cut -d' ' -f1)
echo "file hash here: $HERE"
echo "Phase 0 hash:   $PHASE0_NK_SHA"
python tensor_hash.py runs/p0_nk_here/lora.pt
if [[ "$HERE" == "$PHASE0_NK_SHA" ]]; then echo "CROSS-HOST: PASS (identical file)"; else echo "CROSS-HOST: file differs; compare the tensor hash above with the next pod's"; fi

echo "=== 3. Plumbing test: 60 batches of the first run, scored at 0 and 60 ==="
read -r SEED REGIME LR WD < <(grep -v '^#' "$RUNS_FILE" | grep -v '^$' | head -1)
PLAN="plans/s${SEED}_${REGIME}.json"
python -u make_phase1_plan.py --seed "$SEED" --regime "$REGIME" --out "$PLAN"
python -u pulse_chase.py --plan "$PLAN" --day0 "$DAY0" --lr "$LR" --out runs/phase1_smoke --smoke 60
KEYS=$(python -c "import json; print(len(json.load(open('$PLAN'))['keys']))")
LINES=$(wc -l < runs/phase1_smoke/scores.jsonl)
[[ "$LINES" == "$(( 2 * KEYS ))" ]] || { echo "FAILED: smoke run wrote $LINES score lines, expected $(( 2 * KEYS ))"; exit 1; }
echo "smoke run OK: $LINES score lines"

echo "=== 4. Pulse-chase runs ==="
while read -r SEED REGIME LR WD; do
    [[ -z "${SEED:-}" || "$SEED" == \#* ]] && continue
    WD="${WD:-0.01}"
    PLAN="plans/s${SEED}_${REGIME}.json"
    [[ -f "$PLAN" ]] || python -u make_phase1_plan.py --seed "$SEED" --regime "$REGIME" --out "$PLAN"
    OUT="runs/phase1/s${SEED}_${REGIME}_lr${LR}_wd${WD}"
    START=$(date +%s)
    python -u pulse_chase.py --plan "$PLAN" --day0 "$DAY0" --lr "$LR" --weight-decay "$WD" --out "$OUT"
    echo "$OUT took $(( $(date +%s) - START )) s"
done < "$RUNS_FILE"
echo "PHASE 1 RUNS FINISHED"
