#!/bin/bash
# Phase 1 pulse-chase runs (Amendment 8, section 2) on a RunPod pod with the
# global volume at /workspace-global. One pod per seed, from the repo folder
# (data/ from phase0_pkg.tgz):
#   bash phase1.sh phase1_runs_s101.txt
#   RULE_SMOKE=1 bash phase1.sh phase1_runs_s101.txt   (also the rule smoke test)
#
# The runs file has one run per line: <seed> <regime> <lr> [weight_decay].
#
# The pod first checks: the volume is really mounted, exact package versions,
# cached scoring = uncached scoring (must pass), and that a Phase 0 training run
# gives the same weights here as on the Phase 0 pod (reported). Each run is saved
# to the volume, with its hashes, as soon as it ends; a run already saved there
# is skipped, so a replacement pod continues where the last one stopped. At the
# end the pod deletes itself (never if the volume is missing or a copy failed).

set -uo pipefail
RUNS_FILE="$1"
export AGENT_MODEL=gemma3-1b
export USE_HUB_KERNELS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
VOLUME=/workspace-global
SAVE_DIR="$VOLUME/results/phase1"
DAY0="$VOLUME/results/correction/runs/gemma3_v5/lora.pt"
# Exact versions from Phase 0, on runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404.
PINNED="transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0"
PHASE0_NK_SHA=76345d8298c04c795004711afa4bd0c4130183e4ec0e8c8934d32d42944b66fb
POD_LOGS="$SAVE_DIR/pods/$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-local}"
COPY_FAILED=0
mkdir -p logs runs plans

volume_ok() {
    [[ -f "$VOLUME/VOLUME_MOUNTED" ]] && findmnt "$VOLUME" > /dev/null
}
if ! volume_ok; then
    echo "FAILED: $VOLUME is not the mounted volume (no VOLUME_MOUNTED marker). Stopping, pod kept."
    exit 1
fi
exec > >(tee logs/phase1.out) 2>&1

save_logs_and_delete_pod() {
    STATUS=$?
    if ! volume_ok; then
        echo "VOLUME NOT MOUNTED: the pod is NOT deleted"
        exit 1
    fi
    echo "=== Saving this pod's logs to $POD_LOGS (exit status $STATUS) ==="
    mkdir -p "$POD_LOGS"
    if cp -r logs plans "$RUNS_FILE" "$POD_LOGS/" && [[ "$COPY_FAILED" == "0" ]]; then
        (cd "$POD_LOGS" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
        echo "exit status $STATUS, finished $(date -u)" > "$POD_LOGS/DONE"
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
trap save_logs_and_delete_pod EXIT

echo "=== 0. Versions and host ==="
git log --oneline -1
pip install -q $PINNED
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
pip freeze > logs/pip_freeze.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "host: ${RUNPOD_DC_ID:-?} pod ${RUNPOD_POD_ID:-?}"
test -f "$DAY0" || { echo "FAILED: day-0 agent not found at $DAY0"; exit 1; }
sha256sum "$DAY0"

echo "=== 1. Cached scoring gives the same numbers as uncached (must pass) ==="
python -u check_score_cache.py "$DAY0" | tee logs/check_score_cache.out
grep -q "RESULT: PASS" logs/check_score_cache.out || { echo "FAILED: cached scoring check"; exit 1; }

echo "=== 2. Same weights on this host as on the Phase 0 host (reported) ==="
python -u train_bc.py --run-name p0_nk_here --data data/scrubbed_skill_train.jsonl \
    --limit 2000 --validation-limit 32 --lr 2.5e-4 --cosine --bf16 --pad-to-batch
HERE=$(sha256sum runs/p0_nk_here/lora.pt | cut -d' ' -f1)
python tensor_hash.py runs/p0_nk_here/lora.pt
if [[ "$HERE" == "$PHASE0_NK_SHA" ]]; then echo "CROSS-HOST: PASS (identical file)"; else echo "CROSS-HOST: DIFFERS ($HERE)"; fi

if [[ "${RULE_SMOKE:-0}" == "1" ]]; then
    echo "=== 3. Rule smoke test: naive, gist, masked (Amendment 8, section 4) ==="
    START=$(date +%s)
    bash rule_smoke.sh "$DAY0" > logs/rule_smoke.out 2>&1
    echo "rule_smoke.sh exit $? in $(( $(date +%s) - START )) s"
    python rule_smoke_checks.py | tee logs/rule_smoke_checks.out
    mkdir -p logs/rule_smoke_rows
    for RULE in naive gist masked; do
        cp runs/exp0_rules/${RULE}_best/day2/train.json logs/rule_smoke_rows/${RULE}_day2_train.json 2>/dev/null || true
    done
fi

echo "=== 4. Pulse-chase runs ==="
while read -r SEED REGIME LR WD; do
    [[ -z "${SEED:-}" || "$SEED" == \#* ]] && continue
    WD="${WD:-0.01}"
    NAME="s${SEED}_${REGIME}_lr${LR}_wd${WD}"
    if [[ -f "$SAVE_DIR/runs/$NAME/DONE" ]] && (cd "$SAVE_DIR/runs/$NAME" && sha256sum -c --quiet SHA256SUMS); then
        echo "$NAME: already saved on the volume, skipped"
        continue
    fi
    PLAN="plans/s${SEED}_${REGIME}.json"
    [[ -f "$PLAN" ]] || python -u make_phase1_plan.py --seed "$SEED" --regime "$REGIME" --out "$PLAN" < /dev/null
    OUT="runs/phase1/$NAME"
    rm -rf "$OUT"
    START=$(date +%s)
    python -u pulse_chase.py --plan "$PLAN" --day0 "$DAY0" --lr "$LR" --weight-decay "$WD" --out "$OUT" < /dev/null
    RUN_STATUS=$?
    echo "$NAME: exit $RUN_STATUS after $(( $(date +%s) - START )) s"
    if [[ "$RUN_STATUS" == "3" ]]; then
        echo "ROUTING CHECK FAILED in $NAME: no further Phase 1 run (Amendment 8, 2.2)"
        break
    fi
    if [[ "$RUN_STATUS" != "0" ]]; then
        echo "FAILED: $NAME did not finish; it is not saved, and the next pod runs it again"
        continue
    fi
    DEST="$SAVE_DIR/runs/$NAME"
    rm -rf "$DEST"
    mkdir -p "$DEST"
    if cp -r "$OUT"/. "$DEST/" && cp "$PLAN" "$DEST/plan.json"; then
        (cd "$DEST" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
        echo "pod ${RUNPOD_POD_ID:-local}, $(date -u)" > "$DEST/DONE"
        sync
        echo "$NAME: saved to $DEST"
    else
        echo "COPY FAILED for $NAME"
        COPY_FAILED=1
    fi
done < "$RUNS_FILE"
echo "PHASE 1 POD FINISHED"
