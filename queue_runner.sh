#!/bin/bash
# Runs jobs that appear in the queue/ folder, one at a time, so experiments can
# be started remotely by dropping a file into queue/ (Claude can do this through
# the connected folder while you are away).
#
# Start it once on the Mac and leave it running:
#   caffeinate -dims bash queue_runner.sh
#
# A job is a file queue/<name>.job with ONE line, for example:
#   python train_bc.py --run-name bc_day0_x --init-from bc_day0_os --oversample 5
#
# For safety only these scripts may run, and the line may not contain shell
# characters like ; & | ` $ > <. Anything else is refused and logged.
# Output of each job goes to runs/<name>.out; a log is kept in runs/queue.log.
# To stop the runner: Ctrl-C in its terminal.

mkdir -p queue queue/done queue/refused runs
ALLOWED="^python (record_demos|train_bc|eval_agent|eval_accuracy|dagger|summarize|run_solver|night|probes)\.py( [A-Za-z0-9_./=-]+)*$"

echo "$(date '+%m-%d %H:%M') queue runner started" >> runs/queue.log
while true; do
    for job in $(ls queue/*.job 2>/dev/null | sort); do
        name=$(basename "$job" .job)
        line=$(head -n 1 "$job" | tr -d '\r')
        if [[ "$line" =~ $ALLOWED ]] && [[ "$line" != *[\;\&\|\`\$\<\>]* ]]; then
            echo "$(date '+%m-%d %H:%M') start  $name: $line" >> runs/queue.log
            mv "$job" "queue/done/$name.job"
            $line > "runs/$name.out" 2>&1
            status=$?
            echo "$(date '+%m-%d %H:%M') finish $name (exit $status)" >> runs/queue.log
        else
            echo "$(date '+%m-%d %H:%M') REFUSED $name: $line" >> runs/queue.log
            mv "$job" "queue/refused/$name.job"
        fi
    done
    sleep 30
done
