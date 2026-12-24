# Checks for the Gemma 3 1B port (PREREG Amendment 5), before any training.
#
#   python smoke_checks.py
#
# 1. Is the Gemma 3 1B tokenizer the same as FunctionGemma's on plain text?
# 2. How many tokens does a code take inside the new plain-text action,
#    and how many codes would pass the "exactly 4 tokens" canary filter?
# 3. Does the constrained-decoding grammar allow every action in the
#    training data, token by token, exactly as training writes it?

import json
import os
import random

os.environ["AGENT_MODEL"] = "gemma3-1b"

from transformers import AutoTokenizer

import agent_task
from agent_task import ActionGrammar, PROMPT_TOOLS, full_messages, prompt_messages
from world import CODE_ALPHABET, CODE_LENGTH

gemma = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
functiongemma = AutoTokenizer.from_pretrained("google/functiongemma-270m-it")
rng = random.Random(0)
codes = ["".join(rng.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH)) for _ in range(2000)]

print("=== 1. Same tokenizer on plain text? ===")
same = 0
samples = codes + ['open_vault("P64444")', 'place("table", "south")', "You see:\n- sign: 1 south 10 west (go west)"]
for text in samples:
    if gemma(text, add_special_tokens=False)["input_ids"] == functiongemma(text, add_special_tokens=False)["input_ids"]:
        same += 1
print(f"identical token ids for {same} of {len(samples)} strings")
print("vocab sizes:", len(gemma), len(functiongemma))

print()
print("=== 2. Code token counts inside the plain-text action ===")
counts = {}
for code in codes:
    before = gemma('open_vault("', add_special_tokens=False)["input_ids"]
    full = gemma(f'open_vault("{code}")', add_special_tokens=False)["input_ids"]
    after = gemma('")', add_special_tokens=False)["input_ids"]
    clean = full[:len(before)] == before and full[len(full) - len(after):] == after
    n = len(full) - len(before) - len(after) if clean else -1
    counts[n] = counts.get(n, 0) + 1
for n in sorted(counts):
    label = "does not split cleanly at the quotes" if n == -1 else f"{n} tokens"
    print(f"  {label}: {counts[n]} codes ({100 * counts[n] / len(codes):.1f}%)")

print()
print("=== 3. Grammar allows every training action as training writes it ===")
stop_ids = [gemma.convert_tokens_to_ids("<end_of_turn>"), gemma.eos_token_id]
grammar = ActionGrammar(gemma, stop_ids)
rows = [json.loads(line) for line in open("data/curated_v4_train.jsonl")]
actions = sorted(set(r["action"] for r in rows))
print(f"{len(actions)} distinct actions in curated_v4_train")
blocked = []
for action in actions:
    prompt = gemma.apply_chat_template(prompt_messages("x"), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False)
    full = gemma.apply_chat_template(full_messages("x", action), tools=PROMPT_TOOLS, tokenize=False)
    prompt_ids = gemma(prompt, add_special_tokens=False)["input_ids"]
    full_ids = gemma(full, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        blocked.append((action, "prompt is not a prefix"))
        continue
    answer = full_ids[len(prompt_ids):]
    for k in range(len(answer)):
        allowed = grammar.allowed(answer[:k])
        if allowed is not None and answer[k] not in allowed:
            blocked.append((action, f"token {k} ({gemma.decode([answer[k]])!r}) not allowed"))
            break
        if answer[k] in stop_ids:
            break
print(f"blocked: {len(blocked)} of {len(actions)}")
for action, reason in blocked[:15]:
    print("  ", action, "->", reason)
