# Week 2, step 2: imitation training ("behaviour cloning") on the solver's games.
#
# LoRA on FunctionGemma-270M. Loss only on the answer (the function call),
# never on the observation text.
#
#   python train_bc.py                 # full run -> runs/bc_day0/
#   python train_bc.py --limit 400     # quick timing test on 400 examples
#
# DAgger rounds continue from an earlier run and add the labelled agent games:
#   python train_bc.py --run-name dagger_r1 --init-from bc_day0 \
#       --extra data/dagger_day0_round1.jsonl --demo-sample 6000
#
# Output in runs/<run name>/: log.jsonl and lora.pt (the LoRA weights only).

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID, PROMPT_TOOLS, full_messages, prompt_messages

parser = argparse.ArgumentParser()
parser.add_argument("--day", type=int, default=0)
parser.add_argument("--run-name", default=None)
parser.add_argument("--data", default=None, help="custom training jsonl path")
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--bf16", action="store_true",
                    help="train the forward pass in bf16 autocast on CUDA (PREREG Amendment 6); "
                         "weights, LoRA and optimizer stay fp32; validation stays fp32")
parser.add_argument("--pad-to-batch", action="store_true",
                    help="pad each batch to its own longest example (rounded up to 32), not the longest in the data; faster on CUDA")
parser.add_argument("--validation-limit", type=int, default=400,
                    help="validation examples (400 for every real run; smaller only for smoke tests)")
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--init-from", default=None, help="start from this run's lora.pt")
parser.add_argument("--extra", nargs="*", default=[], help="more training files, e.g. DAgger rounds")
parser.add_argument("--demo-sample", type=int, default=None, help="use only this many demo examples")
parser.add_argument("--oversample", type=int, default=1,
                    help="repeat rare actions (place, sleep, open_vault, make, trade) this many times")
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--cosine", action="store_true", help="3%% warmup + cosine decay to 5%% of lr")
parser.add_argument("--deterministic", action="store_true", default=True,
                    help="use deterministic algorithms (on by default)")
parser.add_argument("--allow-nondeterministic", action="store_true",
                    help="explicitly opt out of torch.use_deterministic_algorithms(True)")
args = parser.parse_args()

RUN_NAME = args.run_name or (f"bc_day{args.day}" if args.limit is None else "bc_timing_test")
LORA_RANK = 16
# 4 examples at a time, gradients added up over 2 batches before each update:
# the same as batches of 8, with about half the memory.
BATCH_SIZE = 4
ACCUMULATE = 2
LEARNING_RATE = args.lr
LOG_EVERY = 100
SEED = 0

random.seed(SEED)
torch.manual_seed(SEED)
if not args.allow_nondeterministic:
    torch.use_deterministic_algorithms(True)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("device:", device)
if args.bf16 and device != "cuda":
    print("note: --bf16 only applies on CUDA; training in fp32 here")

run_folder = os.path.join("runs", RUN_NAME)
os.makedirs(run_folder, exist_ok=True)


# ---- Model ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
pad_id = tokenizer.pad_token_id

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=LORA_RANK,
    lora_alpha=2 * LORA_RANK,
    lora_dropout=0.0,
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
model.print_trainable_parameters()

if args.init_from:
    saved = torch.load(os.path.join("runs", args.init_from, "lora.pt"))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in saved:
                p.copy_(saved[n].to(device))
    print("starting from", args.init_from)


# ---- Data ----

def tokenize(rows):
    examples = []
    for row in rows:
        prompt_text = tokenizer.apply_chat_template(prompt_messages(row["observation"]), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False)
        full_text = tokenizer.apply_chat_template(full_messages(row["observation"], row["action"]), tools=PROMPT_TOOLS, tokenize=False)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        examples.append({"ids": full_ids, "prompt_length": len(prompt_ids)})
    return examples


data_path = args.data or f"data/demos_day{args.day}_train.jsonl"
print("loading training data from", data_path)
train_rows = [json.loads(line) for line in open(data_path)]
validation_rows = [json.loads(line) for line in open(f"data/demos_day{args.day}_validation.jsonl")]
random.shuffle(train_rows)
if args.demo_sample:
    train_rows = train_rows[:args.demo_sample]
for path in args.extra:
    extra_rows = [json.loads(line) for line in open(path)]
    print(f"adding {len(extra_rows)} examples from {path}")
    train_rows += extra_rows
# Rare actions are a tiny share of the data, so the model barely learns them.
# Repeating them makes each one count more.
RARE = ("place(", "sleep(", "open_vault(", "make(", "trade(")
if args.oversample > 1:
    rare_rows = [r for r in train_rows if r["action"].startswith(RARE)]
    train_rows += rare_rows * (args.oversample - 1)
    print(f"repeated {len(rare_rows)} rare examples {args.oversample} times")
random.shuffle(train_rows)
if args.limit:
    train_rows = train_rows[:args.limit]
validation_rows = random.Random(SEED).sample(validation_rows, min(args.validation_limit, len(validation_rows)))

train_examples = tokenize(train_rows)
validation_examples = tokenize(validation_rows)
all_examples = train_examples + validation_examples

# Every batch gets the same shape (on a Mac, new shapes mean new compiled GPU
# programs and growing memory). Sizes come from the data, rounded up.
longest = max(len(e["ids"]) for e in all_examples)
longest_answer = max(len(e["ids"]) - e["prompt_length"] for e in all_examples)
MAX_LENGTH = ((longest + 31) // 32) * 32
ANSWER_WINDOW = ((longest_answer + 15) // 16) * 16
print(f"{len(train_examples)} training examples, {len(validation_examples)} validation examples")
if args.pad_to_batch:
    print(f"each batch padded to its own longest example (at most {MAX_LENGTH}), loss over the last {ANSWER_WINDOW} positions")
else:
    print(f"batches padded to {MAX_LENGTH} tokens, loss over the last {ANSWER_WINDOW} positions")


def make_batch(batch):
    input_ids, attention_mask, targets = [], [], []
    length = MAX_LENGTH
    if args.pad_to_batch:
        length = ((max(len(e["ids"]) for e in batch) + 31) // 32) * 32
    for example in batch:
        padding = length - len(example["ids"])
        input_ids.append([pad_id] * padding + example["ids"])
        attention_mask.append([0] * padding + [1] * len(example["ids"]))
        answer = example["ids"][example["prompt_length"]:]
        targets.append([-100] * (ANSWER_WINDOW - len(answer)) + answer)
    input_ids = torch.tensor(input_ids, device=device)
    attention_mask = torch.tensor(attention_mask, device=device)
    targets = torch.tensor(targets, device=device)
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    return input_ids, attention_mask, position_ids, targets


def batch_loss(batch):
    input_ids, attention_mask, position_ids, targets = make_batch(batch)
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        logits_to_keep=ANSWER_WINDOW + 1,
    ).logits[:, :-1, :]
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)


def validation_loss():
    model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, len(validation_examples), BATCH_SIZE):
            batch = validation_examples[start:start + BATCH_SIZE]
            if len(batch) < BATCH_SIZE:
                break   # keep the shape fixed
            losses.append(batch_loss(batch).item())
    model.train()
    if device == "mps":
        torch.mps.empty_cache()
    return sum(losses) / len(losses)


# ---- Training ----

log_file = open(os.path.join(run_folder, "log.jsonl"), "w")
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)

print(f"validation loss before training: {validation_loss():.4f}")
model.train()
start_time = time.time()
batch_number = 0
total_batches = args.epochs * (len(train_examples) // BATCH_SIZE)
total_steps = max(1, total_batches // ACCUMULATE)
warmup_steps = max(1, int(0.03 * total_steps))
step_number = 0

for epoch in range(args.epochs):
    random.shuffle(train_examples)
    recent = []
    for start in range(0, len(train_examples) - BATCH_SIZE + 1, BATCH_SIZE):
        if args.bf16 and device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = batch_loss(train_examples[start:start + BATCH_SIZE])
        else:
            loss = batch_loss(train_examples[start:start + BATCH_SIZE])
        (loss / ACCUMULATE).backward()
        recent.append(loss.item())
        batch_number += 1
        if batch_number % ACCUMULATE == 0:
            step_number += 1
            if args.cosine:
                if step_number <= warmup_steps:
                    cur_lr = LEARNING_RATE * (step_number / warmup_steps)
                else:
                    progress = min(1.0, (step_number - warmup_steps) / max(1, total_steps - warmup_steps))
                    cur_lr = LEARNING_RATE * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            optimizer.step()
            optimizer.zero_grad()

        if batch_number % LOG_EVERY == 0:
            elapsed = time.time() - start_time
            remaining = elapsed / batch_number * (total_batches - batch_number)
            entry = {"batch": batch_number, "of": total_batches,
                     "train_loss": round(sum(recent) / len(recent), 4),
                     "seconds": round(elapsed), "minutes_left": round(remaining / 60, 1)}
            print(entry, flush=True)
            log_file.write(json.dumps(entry) + "\n")
            log_file.flush()
            recent = []
            if device == "mps":
                torch.mps.empty_cache()

final = {"done": True, "validation_loss": round(validation_loss(), 4), "bf16": bool(args.bf16 and device == "cuda"),
         "minutes": round((time.time() - start_time) / 60, 1)}
print(final)
log_file.write(json.dumps(final) + "\n")
log_file.close()

lora = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
torch.save(lora, os.path.join(run_folder, "lora.pt"))
print("saved", os.path.join(run_folder, "lora.pt"))
