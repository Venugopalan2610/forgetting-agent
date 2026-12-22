#!/bin/bash
# Turnkey runner & packager for the 15-day experiment.
#
# Usage:
#   bash run_pod.sh pack [agent_name]        # On Mac: bundle pod_pkg.tgz (default: curated_v1)
#   bash run_pod.sh pilot [extra_flags...]   # 5-day pre-flight pilot (naive + raw, seed 0)
#   bash run_pod.sh full  [extra_flags...]   # On RTX 4090: Day-0 baseline + 15 days x 3 seeds (4 rules parallel)
#   bash run_pod.sh seed <s_num> [flags...]  # Run a single seed (4 rules parallel, 15 days)
#
# Example without renames:
#   bash run_pod.sh full --no-renames

set -euo pipefail

MODE="${1:-help}"
shift || true

if [[ "$MODE" == "pack" ]]; then
    AGENT="${1:-curated_v1}"
    LORA="runs/$AGENT/lora.pt"
    if [[ ! -f "$LORA" ]]; then
        echo "FAILED: $LORA not found." >&2
        exit 1
    fi
    TMP_DIR=$(mktemp -d)
    mkdir -p "$TMP_DIR/forgetting-agent/runs/$AGENT"
    cp world.py agent_task.py solver.py night.py probes.py eval_agent.py report.py run_pod.sh \
       "$TMP_DIR/forgetting-agent/"
    cp "$LORA" "$TMP_DIR/forgetting-agent/runs/$AGENT/lora.pt"
    tar czf pod_pkg.tgz -C "$TMP_DIR" forgetting-agent
    rm -rf "$TMP_DIR"
    ls -lh pod_pkg.tgz
    echo "Packed pod_pkg.tgz with Day-0 agent: $LORA"
    exit 0
fi

mkdir -p logs runs data

# The frozen day-0 agent, named explicitly and required by night.py.
# Override with: DAY0_AGENT=runs/<name>/lora.pt bash run_pod.sh ...
DAY0_AGENT="${DAY0_AGENT:-runs/curated_v1/lora.pt}"
if [[ "$MODE" != "help" && ! -f "$DAY0_AGENT" ]]; then
    echo "FAILED: day-0 agent $DAY0_AGENT not found." >&2
    exit 1
fi

run_rule_days() {
    local rule="$1"
    local seed="$2"
    local max_day="$3"
    shift 3
    local extra=("$@")
    local log="logs/${rule}_s${seed}.log"

    echo "$(date '+%H:%M:%S') [seed=$seed rule=$rule] start days 1..$max_day ${extra[*]:-}" | tee -a logs/all.log >> "$log"
    for (( d=1; d<=max_day; d++ )); do
        for part in play train test score; do
            echo "$(date '+%H:%M:%S') start day $d $part" >> "$log"
            if python night.py --rule "$rule" --day "$d" --seed "$seed" --part "$part" \
                    --day0-agent "$DAY0_AGENT" ${extra[@]+"${extra[@]}"} >> "$log" 2>&1; then
                status=0
            else
                status=$?
            fi
            echo "$(date '+%H:%M:%S') finish day $d $part exit $status" >> "$log"
            if [[ "$status" -ne 0 ]]; then
                echo "FAILED" >> "$log"
                return 1
            fi
        done
    done
    echo "$(date '+%H:%M:%S') [seed=$seed rule=$rule] DONE" | tee -a logs/all.log >> "$log"
}

run_baseline() {
    local seed="$1"
    shift
    local extra=("$@")
    local log="logs/baseline_s${seed}.log"
    echo "$(date '+%H:%M:%S') [seed=$seed] Day-0 baseline start (agent=$DAY0_AGENT) ${extra[*]:-}" | tee -a logs/all.log >> "$log"
    for part in test score; do
        echo "$(date '+%H:%M:%S') start day 0 $part" >> "$log"
        if python night.py --rule naive --day 0 --seed "$seed" --part "$part" \
                --day0-agent "$DAY0_AGENT" ${extra[@]+"${extra[@]}"} >> "$log" 2>&1; then
            status=0
        else
            status=$?
        fi
        echo "$(date '+%H:%M:%S') finish day 0 $part exit $status" >> "$log"
        if [[ "$status" -ne 0 ]]; then
            echo "FAILED" >> "$log"
            echo "$(date '+%H:%M:%S') [seed=$seed] Day-0 baseline $part FAILED (exit $status; see $log)" | tee -a logs/all.log >&2
            return 1
        fi
    done
    echo "$(date '+%H:%M:%S') [seed=$seed] Day-0 baseline DONE" | tee -a logs/all.log >> "$log"
}

run_one_seed() {
    local seed="$1"
    local max_day="$2"
    local rules_str="$3"
    shift 3
    local extra=("$@")

    if ! run_baseline "$seed" ${extra[@]+"${extra[@]}"}; then
        exit 1
    fi

    local pids=()
    for rule in $rules_str; do
        run_rule_days "$rule" "$seed" "$max_day" ${extra[@]+"${extra[@]}"} &
        pids+=("$!")
    done

    local fail=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            fail=1
        fi
    done
    if [[ "$fail" -ne 0 ]]; then
        echo "$(date '+%H:%M:%S') [seed=$seed] FAILED (check logs/*_s${seed}.log)" | tee -a logs/all.log >&2
        exit 1
    fi
    echo "$(date '+%H:%M:%S') [seed=$seed] ALL RULES FINISHED" | tee -a logs/all.log
}

case "$MODE" in
    # Every run is deterministic, seed 0 included: day 1 must come out identical
    # across the 4 rules, so later differences come from the rule alone.
    pilot)
        run_one_seed 0 5 "naive raw" --deterministic "$@"
        ;;
    seed)
        SEED_NUM="${1:?Usage: bash run_pod.sh seed <0|1|2> [extra_flags...]}"
        shift
        run_one_seed "$SEED_NUM" 15 "naive raw gist masked" --deterministic "$@"
        ;;
    full)
        run_one_seed 0 15 "naive raw gist masked" --deterministic "$@"
        run_one_seed 1 15 "naive raw gist masked" --deterministic "$@"
        run_one_seed 2 15 "naive raw gist masked" --deterministic "$@"
        tar czf results_3seeds.tgz runs/exp* data/exp* logs/
        echo "All 3 seeds complete -> results_3seeds.tgz"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
