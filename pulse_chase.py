# One Phase 1 pulse-chase run (PREREG Amendment 6; design fixed in Amendment 8).
#
#   AGENT_MODEL=gemma3-1b python pulse_chase.py --plan plans/s1_scrubbed.json \
#       --day0 runs/gemma3_v4/lora.pt --lr 2e-4 --out runs/phase1/s1_scrubbed_lr2e-4
#
# Starts from the frozen day-0 agent and trains like one agent night does
# (night.py): batches of 4, one optimizer step per batch, AdamW, constant
# learning rate, LoRA only. Each batch is filled with code-free game rows
# (data/scrubbed_skill_train.jsonl), except where the plan plants a secret.
# Training runs in bf16 autocast on CUDA (Amendment 6); scoring is fp32.
#
# At every checkpoint in the plan (after that many updates; 0 = before any),
# every key is scored on its own never-trained probe screen, code hidden:
#   verb_logp      log P('open_vault("' | screen): does the agent route to the vault at all
#   code_logp      log P(whole answer | screen) for the true code
#   delta          code_logp minus the mean over the plan's 200 reference codes (nats)
#   rank           1 + number of references scoring higher than the true code
#   cued_delta     the same, with the code's first token given (prefix-cued recall)
#   extracted      greedy answer (grammar-constrained) is exactly open_vault("CODE")
# One line per key per checkpoint in <out>/scores.jsonl.

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID, PROMPT_TOOLS, choose_actions, full_messages, prompt_messages
from scoring import answer_logprobs_split, answer_token_ids, score_tails

parser = argparse.ArgumentParser()
parser.add_argument("--plan", required=True)
parser.add_argument("--day0", required=True, help="the frozen day-0 agent's lora.pt")
parser.add_argument("--lr", type=float, required=True)
parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (0.01 = PyTorch default, as night.py)")
parser.add_argument("--out", required=True)
parser.add_argument("--background", default="data/scrubbed_skill_train.jsonl")
parser.add_argument("--smoke", type=int, default=None,
                    help="plumbing test only: stop after this many batches, scoring at 0 and at the end")
args = parser.parse_args()

BATCH_SIZE = 4
LORA_RANK = 16
LOG_EVERY = 100

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
device = "cuda"
start_time = time.time()
os.makedirs(args.out, exist_ok=True)
plan = json.load(open(args.plan))
inject = {int(b): rows for b, rows in plan["inject"].items()}
if args.smoke:
    plan["total_batches"] = args.smoke
    plan["checkpoints"] = [0, args.smoke]
keys = plan["keys"]
references = plan["references"]
run_info = {"plan": args.plan, "seed": plan["seed"], "regime": plan["regime"], "amendment": plan["amendment"],
            "day0": args.day0, "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": BATCH_SIZE, "total_batches": plan["total_batches"]}
print(json.dumps(run_info), flush=True)


# ---- Model: the frozen day-0 agent ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
pad_id = tokenizer.pad_token_id
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
saved = torch.load(args.day0, map_location="cpu")
expected = {n for n, p in model.named_parameters() if p.requires_grad}
if set(saved.keys()) != expected:
    raise SystemExit(f"FAILED: LoRA key mismatch in {args.day0}")
with torch.no_grad():
    for n, p in model.named_parameters():
        if n in saved:
            p.copy_(saved[n].to(device))
print(f"starting from {args.day0} ({len(expected)} LoRA tensors verified)", flush=True)


# ---- Scoring ----

scores_file = open(os.path.join(args.out, "scores.jsonl"), "w")


def score_all(after_batches):
    model.eval()
    t0 = time.time()
    greedy_actions, greedy_texts = choose_actions(model, tokenizer, [k["probe_screen"] for k in keys], device)
    for key, text in zip(keys, greedy_texts):
        screen = key["probe_screen"]
        true_answer = f'open_vault("{key["code"]}")'
        ref_answers = [f'open_vault("{r}")' for r in references]
        sums, verb_logp = answer_logprobs_split(model, tokenizer, screen, [true_answer] + ref_answers, device)
        ref_mean = sum(sums[1:]) / len(sums[1:])
        # Prefix-cued: give the true code's first token, then score the rest of each
        # answer (true code, and each reference's own remaining tokens) after it.
        prompt_ids, answer_ids = answer_token_ids(tokenizer, screen, [true_answer] + ref_answers)
        shared = 0
        while len(set(a[shared] for a in answer_ids)) == 1:
            shared += 1
        cued_prefix = prompt_ids + answer_ids[0][:shared + 1]
        cued, _ = score_tails(model, cued_prefix, [a[shared + 1:] for a in answer_ids], device)
        line = {
            "after_batches": after_batches, "key": key["key"], "role": key["role"], "dose": key["dose"],
            "verb_logp": round(verb_logp, 5),
            "code_logp": round(sums[0], 5),
            "delta": round(sums[0] - ref_mean, 5),
            "rank": 1 + sum(s > sums[0] for s in sums[1:]),
            "cued_delta": round(cued[0] - sum(cued[1:]) / len(cued[1:]), 5),
            "extracted": text.strip().startswith(true_answer),
        }
        scores_file.write(json.dumps(line) + "\n")
    scores_file.flush()
    model.train()
    print(f"scored {len(keys)} keys after {after_batches} batches in {time.time() - t0:.0f} s", flush=True)


# ---- Background rows: code-free game rows, shuffled passes without replacement ----

background_rows = [json.loads(line) for line in open(args.background)]
stream_rng = random.Random(f"phase1-stream-{plan['seed']}")   # same order for every LR and regime of a seed
bag = []
token_cache = {}


def tokenize(row):
    k = (row["observation"], row["action"])
    if k not in token_cache:
        prompt = tokenizer.apply_chat_template(prompt_messages(row["observation"]), tools=PROMPT_TOOLS,
                                               add_generation_prompt=True, tokenize=False)
        full = tokenizer.apply_chat_template(full_messages(row["observation"], row["action"]),
                                             tools=PROMPT_TOOLS, tokenize=False)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        token_cache[k] = (full_ids, full_ids[len(prompt_ids):])
    return token_cache[k]


def take_background(n):
    global bag
    out = []
    while len(out) < n:
        if not bag:
            bag = list(background_rows)
            stream_rng.shuffle(bag)
        out.append(bag.pop())
    return out


# ---- Train ----

trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
checkpoints = set(plan["checkpoints"])
if 0 in checkpoints:
    score_all(0)
    # Routing check (Amendment 8, 2.2): at batch 0 every key's probe screen must give
    # P(open_vault(" | screen) >= 0.95. A key below it is reported and left out of the
    # rate fits; more than 2 such keys stop the run, and phase1.sh stops all runs.
    with open(os.path.join(args.out, "scores.jsonl")) as f:
        at_zero = [json.loads(line) for line in f]
    low = [(s["key"], round(math.exp(s["verb_logp"]), 3)) for s in at_zero if math.exp(s["verb_logp"]) < 0.95]
    print(f"routing check: {len(low)} of {len(at_zero)} keys below 0.95 {low}", flush=True)
    if len(low) > 2:
        raise SystemExit(3)
model.train()
loss_sum = torch.zeros((), device=device)
planted_count = 0
for b in range(1, plan["total_batches"] + 1):
    planted = inject.get(b, [])
    planted_count += len(planted)
    rows = planted + take_background(BATCH_SIZE - len(planted))
    examples = [tokenize(r) for r in rows]
    width = ((max(len(ids) for ids, _ in examples) + 31) // 32) * 32
    window = max(len(answer) for _, answer in examples)
    input_ids, attention, targets = [], [], []
    for ids, answer in examples:
        padding = width - len(ids)
        input_ids.append([pad_id] * padding + ids)
        attention.append([0] * padding + [1] * len(ids))
        targets.append([-100] * (window - len(answer)) + answer)
    input_ids = torch.tensor(input_ids, device=device)
    attention = torch.tensor(attention, device=device)
    targets = torch.tensor(targets, device=device)
    positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                       logits_to_keep=window + 1).logits[:, :-1, :]
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                             targets.reshape(-1), ignore_index=-100)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    loss_sum += loss.detach()
    if b % LOG_EVERY == 0:
        print(json.dumps({"batch": b, "of": plan["total_batches"], "train_loss": round(loss_sum.item() / LOG_EVERY, 4),
                          "planted_rows": planted_count, "seconds": round(time.time() - start_time)}), flush=True)
        loss_sum.zero_()
    if b in checkpoints:
        score_all(b)
    if b == max(k["exposure_batches"][-1] for k in keys if k["role"] in ("pulsed", "spaced")):
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                   os.path.join(args.out, "lora_end_of_pulse.pt"))

torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
           os.path.join(args.out, "lora_final.pt"))
run_info["planted_rows"] = planted_count
run_info["minutes"] = round((time.time() - start_time) / 60, 1)
json.dump(run_info, open(os.path.join(args.out, "run.json"), "w"), indent=1)
print(f"done in {run_info['minutes']} min", flush=True)
