# Send a training run's log to Weights & Biases while it trains.
#
# Reads runs/<name>/log.jsonl (written by train_bc.py) from the top, then
# keeps following new lines until training writes its final "done" line.
# It only reads the log file, so it never touches the training itself.
#
# Usage:
#   python wandb_watch.py curated_v4

import json
import os
import sys
import time

import wandb

name = sys.argv[1]
log_path = os.path.join("runs", name, "log.jsonl")

while not os.path.exists(log_path):
    print("waiting for", log_path)
    time.sleep(30)

run = wandb.init(project="forgetting-agent", name=name, job_type="train",
                 config={"run": name, "log": log_path})

log = open(log_path)
partial = ""

while True:
    line = log.readline()
    if line == "":
        time.sleep(15)
        continue

    # a line without a newline is still being written; wait for the rest
    partial += line
    if not partial.endswith("\n"):
        continue
    entry = json.loads(partial)
    partial = ""

    if entry.get("done"):
        wandb.log({"validation_loss": entry["validation_loss"],
                   "training_minutes": entry["minutes"]})
        print("training finished:", entry)
        break

    wandb.log({"train_loss": entry["train_loss"],
               "minutes_left": entry["minutes_left"],
               "progress": entry["batch"] / entry["of"]},
              step=entry["batch"])
    print("batch", entry["batch"], "loss", entry["train_loss"])

run.finish()
