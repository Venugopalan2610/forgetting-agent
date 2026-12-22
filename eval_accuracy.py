# Is the model able to learn the teacher's decisions at all?
#
# Takes held-out teacher situations (data/demos_day0_validation.jsonl), asks
# the model for an action in each, and compares with what the teacher did.
# Accuracy is split by kind of action:
#   - high everywhere but bad play  -> drift / copycat: a data problem
#   - walking fine, decisions wrong -> the model cannot learn the decisions:
#                                      try a bigger model
#
#   python eval_accuracy.py --run-name bc_day0
#   python eval_accuracy.py --run-name bc_day0 --limit 300     # quicker

import argparse
import json
import os
import random
from collections import Counter, defaultdict

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID, choose_actions

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--day", type=int, default=0)
parser.add_argument("--limit", type=int, default=600)
parser.add_argument("--batch-size", type=int, default=16)
args = parser.parse_args()

LORA_RANK = 16

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
saved = torch.load(os.path.join("runs", args.run_name, "lora.pt"))
with torch.no_grad():
    for n, p in model.named_parameters():
        if n in saved:
            p.copy_(saved[n].to(device))
model.eval()

rows = [json.loads(line) for line in open(f"data/demos_day{args.day}_validation.jsonl")]

# Keep every decision step (anything that is not walking), then fill up with
# walking steps, so the rare actions are well represented.
decisions = [r for r in rows if not r["action"].startswith("move")]
walking = [r for r in rows if r["action"].startswith("move")]
random.Random(0).shuffle(walking)
sample = decisions[:args.limit // 2] + walking[:args.limit - min(len(decisions), args.limit // 2)]
print(f"{len(sample)} situations: {min(len(decisions), args.limit // 2)} decisions, "
      f"{len(sample) - min(len(decisions), args.limit // 2)} walking")

right = defaultdict(int)
total = defaultdict(int)
mistakes = defaultdict(Counter)
examples = []

for start in range(0, len(sample), args.batch_size):
    batch = sample[start:start + args.batch_size]
    chosen, _ = choose_actions(model, tokenizer, [r["observation"] for r in batch], device)
    for row, action in zip(batch, chosen):
        verb = row["action"].split("(")[0]
        total[verb] += 1
        if action == row["action"]:
            right[verb] += 1
        else:
            wrong_verb = action.split("(")[0] if action else "unreadable"
            mistakes[verb][wrong_verb] += 1
            if len(examples) < 12 and verb != "move":
                examples.append((row["action"], action))
    if device == "mps":
        torch.mps.empty_cache()

print()
print(f"{'teacher action':14s} {'right':>7s} {'of':>5s}   most common mistake")
for verb in sorted(total, key=lambda v: -total[v]):
    common = mistakes[verb].most_common(1)
    common = f"{common[0][0]} ({common[0][1]})" if common else ""
    print(f"{verb:14s} {100 * right[verb] / total[verb]:6.1f}% {total[verb]:5d}   {common}")

all_right = sum(right.values())
all_total = sum(total.values())
decision_right = sum(right[v] for v in total if v != "move")
decision_total = sum(total[v] for v in total if v != "move")
print()
print(f"overall   {100 * all_right / all_total:.1f}%")
print(f"walking   {100 * right['move'] / max(total['move'], 1):.1f}%")
print(f"decisions {100 * decision_right / max(decision_total, 1):.1f}%")
print()
print("some wrong decisions (teacher -> model):")
for teacher, model_action in examples:
    print(f"  {teacher:32s} -> {model_action}")
