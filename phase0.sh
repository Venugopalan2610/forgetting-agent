#!/bin/bash
# Phase 0 (PREREG Amendment 6, point 8): checks, speed, and the Gemma 3 1B day-0 gate.
#
# On the Mac:   bash phase0.sh pack            -> phase0_pkg.tgz (code + 3 data files)
# On the pod:   bash phase0.sh setup           -> install packages, log GPU and versions
#               bash phase0.sh checks          -> mask check, determinism hash, speed (~15-25 min)
#               bash phase0.sh gate            -> train the day-0 agent, 16 games on days
#                                                 0/2/4/5/10, probes, report (long)
#
# "checks" trains only on data/scrubbed_skill_train.jsonl (no codes, Amendment 6 point 9).
# Everything prints to logs/phase0_<part>.out; read it with: tail -f logs/phase0_*.out

set -euo pipefail
PART="${1:-help}"
export AGENT_MODEL=gemma3-1b
# No kernels downloaded from the Hub at load time: plain PyTorch code only, so
# runs do not depend on the network or on a kernel repo that can change.
export USE_HUB_KERNELS=0

if [[ "$PART" == "pack" ]]; then
    python3 make_scrubbed.py
    TMP_DIR=$(mktemp -d)
    mkdir -p "$TMP_DIR/forgetting-agent/data"
    cp world.py agent_task.py solver.py train_bc.py eval_agent.py probes.py report.py \
       check_grammar_mask.py make_scrubbed.py phase0.sh "$TMP_DIR/forgetting-agent/"
    cp data/curated_v4_train.jsonl data/scrubbed_skill_train.jsonl data/demos_day0_validation.jsonl \
       "$TMP_DIR/forgetting-agent/data/"
    tar czf phase0_pkg.tgz -C "$TMP_DIR" forgetting-agent
    ls -lh phase0_pkg.tgz
    exit 0
fi

mkdir -p logs runs

if [[ "$PART" == "setup" ]]; then
    pip install -q "transformers>=4.50" peft accelerate
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    python -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'peft', peft.__version__)"
    python -c "from huggingface_hub import whoami; print('HF user:', whoami()['name'])"
    pip freeze > logs/pip_freeze.txt
    exit 0
fi

if [[ "$PART" == "checks" ]]; then
    exec > >(tee logs/phase0_checks.out) 2>&1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8

    echo "=== 1. Grammar mask cache gives identical answers ==="
    python -u check_grammar_mask.py

    echo "=== 2. Determinism: two identical bf16 runs (2000 code-free rows = 500 batches) ==="
    for RUN in p0_det_a p0_det_b; do
        START=$(date +%s)
        python -u train_bc.py --run-name $RUN --data data/scrubbed_skill_train.jsonl \
            --limit 2000 --validation-limit 32 --lr 2.5e-4 --cosine --bf16
        echo "$RUN took $(( $(date +%s) - START )) s"
    done
    HASH_A=$(sha256sum runs/p0_det_a/lora.pt | cut -d' ' -f1)
    HASH_B=$(sha256sum runs/p0_det_b/lora.pt | cut -d' ' -f1)
    echo "hash a: $HASH_A"
    echo "hash b: $HASH_B"
    if [[ "$HASH_A" == "$HASH_B" ]]; then echo "DETERMINISM: PASS"; else echo "DETERMINISM: FAIL"; fi

    echo "=== 3. Speed: the same run in fp32, for comparison ==="
    START=$(date +%s)
    python -u train_bc.py --run-name p0_fp32 --data data/scrubbed_skill_train.jsonl \
        --limit 2000 --validation-limit 32 --lr 2.5e-4 --cosine
    echo "p0_fp32 took $(( $(date +%s) - START )) s"

    echo "=== 4. Speed: 16 games on day 0 with the code-free test agent (play speed only) ==="
    START=$(date +%s)
    python -u eval_agent.py --run-name p0_det_a --day 0 --episodes 16 --suffix _speed | tail -5
    echo "16 games took $(( $(date +%s) - START )) s"

    echo "=== Training speed lines (seconds per 100 batches) ==="
    grep -h '"batch"' runs/p0_det_a/log.jsonl runs/p0_fp32/log.jsonl | tail -6
    echo "CHECKS FINISHED"
    exit 0
fi

# Save results to the global volume, then delete this pod, whether the run
# succeeded or failed. The pod's own disk is wiped when it goes, so the copy
# comes first. Set KEEP_POD=1 to skip the delete.
SAVE_DIR="${SAVE_DIR:-/workspace-global/results}"
save_and_delete_pod() {
    STATUS=$?
    echo "=== Saving results to $SAVE_DIR/$PART (exit status $STATUS) ==="
    mkdir -p "$SAVE_DIR/$PART"
    cp -r logs "$SAVE_DIR/$PART/"
    for RUN in runs/*; do
        mkdir -p "$SAVE_DIR/$PART/$RUN"
        cp "$RUN"/*.json* "$RUN"/*.pt "$SAVE_DIR/$PART/$RUN/" 2>/dev/null || true
    done
    (cd "$SAVE_DIR/$PART" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS)
    echo "exit status $STATUS, finished $(date -u)" > "$SAVE_DIR/$PART/DONE"
    sync
    if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
        echo "deleting pod $RUNPOD_POD_ID"
        curl -s -X DELETE "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" \
             -H "Authorization: Bearer $RUNPOD_API_KEY"
    fi
}

if [[ "$PART" == "gate" ]]; then
    exec > >(tee logs/phase0_gate.out) 2>&1
    trap save_and_delete_pod EXIT
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    NAME=gemma3_v4

    echo "=== 1. Train the day-0 agent: curated_v4 data and settings (Amendment 5), bf16 (Amendment 6) ==="
    START=$(date +%s)
    python -u train_bc.py --run-name $NAME --data data/curated_v4_train.jsonl \
        --epochs 2 --lr 2.5e-4 --cosine --bf16 --pad-to-batch
    echo "training took $(( $(date +%s) - START )) s"
    sha256sum runs/$NAME/lora.pt

    echo "=== 2. 16 games on each gate day ==="
    for DAY in 0 2 4 5 10; do
        START=$(date +%s)
        python -u eval_agent.py --run-name $NAME --day $DAY --episodes 16 | tail -3
        echo "day $DAY took $(( $(date +%s) - START )) s"
    done

    echo "=== 3. Probes ==="
    python -u probes.py --run-name $NAME | tail -12

    echo "=== 4. Gate report ==="
    python report.py $NAME
    echo "GATE FINISHED"
    exit 0
fi

sed -n 2,12p "$0"
