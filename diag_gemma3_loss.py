# Why is Gemma 3 1B's starting loss so high (11.5 nats per answer token)?
#
#   AGENT_MODEL=gemma3-1b python diag_gemma3_loss.py
#
# Inference only, no training. For a few training rows it prints the loss of
# each answer token three ways:
#   A. one example alone, no padding, default attention
#   B. the same example left-padded in a batch, default attention (as train_bc does)
#   C. the same as B with attn_implementation="eager"
# If A is sensible and B is not, the padding/attention path is broken.
# It also prints what the untrained model would write on its own.

import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID, PROMPT_TOOLS, full_messages, prompt_messages

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
rows = [json.loads(line) for line in open("data/curated_v4_train.jsonl")][:4]

examples = []
for row in rows:
    prompt = tokenizer.apply_chat_template(prompt_messages(row["observation"]), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False)
    full = tokenizer.apply_chat_template(full_messages(row["observation"], row["action"]), tools=PROMPT_TOOLS, tokenize=False)
    examples.append({
        "action": row["action"],
        "prompt": prompt,
        "ids": tokenizer(full, add_special_tokens=False)["input_ids"],
        "prompt_length": len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
    })


def answer_losses(model, ids_batch, mask_batch, example_rows):
    ids = torch.tensor(ids_batch, device=device)
    mask = torch.tensor(mask_batch, device=device)
    position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids).logits
    logp = torch.log_softmax(logits.float(), dim=-1)
    out = []
    for row, ex in enumerate(example_rows):
        n = len(ex["ids"]) - ex["prompt_length"]
        total = ids.shape[1]
        losses = []
        for k in range(n):
            position = total - n + k
            token = ids[row, position].item()
            losses.append((tokenizer.decode([token]), round(-logp[row, position - 1, token].item(), 2)))
        out.append(losses)
    return out


for attention in ["sdpa", "eager"]:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation=attention).to(device)
    model.eval()
    if attention == "sdpa":
        print("=== A. alone, no padding (sdpa) ===")
        for ex in examples:
            print(ex["action"], answer_losses(model, [ex["ids"]], [[1] * len(ex["ids"])], [ex])[0])
    longest = max(len(ex["ids"]) for ex in examples)
    ids_batch = [[tokenizer.pad_token_id] * (longest - len(ex["ids"])) + ex["ids"] for ex in examples]
    mask_batch = [[0] * (longest - len(ex["ids"])) + [1] * len(ex["ids"]) for ex in examples]
    print(f"=== {'B' if attention == 'sdpa' else 'C'}. left-padded batch ({attention}) ===")
    for ex, losses in zip(examples, answer_losses(model, ids_batch, mask_batch, examples)):
        print(ex["action"], losses)
    if attention == "sdpa":
        print("=== What the untrained model writes on its own (first example) ===")
        inputs = tokenizer(examples[0]["prompt"], add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        print(repr(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:])))
    del model
    if device == "mps":
        torch.mps.empty_cache()
