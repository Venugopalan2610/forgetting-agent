# Week 2, step 0: look at exactly what the model will read and write.
#
#   python check_format.py
#
# Prints one full training example as the model sees it, checks that every
# answer in the demos turns into a function call and back again unchanged,
# and reports token lengths (these decide how slow training is).

import json

from transformers import AutoTokenizer

from agent_task import MODEL_ID, PROMPT_TOOLS, full_messages, parse_call, prompt_messages

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
rows = [json.loads(line) for line in open("data/demos_day0_train.jsonl")]

# One example in full. Pick one with a two-argument action.
example = next(r for r in rows if r["action"].startswith("place"))
full_text = tokenizer.apply_chat_template(full_messages(example["observation"], example["action"]), tools=PROMPT_TOOLS, tokenize=False)
prompt_text = tokenizer.apply_chat_template(prompt_messages(example["observation"]), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False)
print("=" * 70)
print(full_text)
print("=" * 70)
print("answer part:", repr(full_text[len(prompt_text):]))
print()

# Every distinct action must survive the round trip: action -> model text -> action.
failures = 0
for action in sorted(set(r["action"] for r in rows)):
    obs = rows[0]["observation"]
    full = tokenizer.apply_chat_template(full_messages(obs, action), tools=PROMPT_TOOLS, tokenize=False)
    prompt = tokenizer.apply_chat_template(prompt_messages(obs), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False)
    if not full.startswith(prompt):
        print("prompt is not a prefix of the full text for", action)
        failures += 1
        continue
    back = parse_call(full[len(prompt):])
    if back != action:
        print(f"round trip failed: {action} -> {back}")
        failures += 1
print(f"round trip: {failures} failures over {len(set(r['action'] for r in rows))} distinct actions")

# Token lengths.
lengths = []
answers = []
for r in rows[::20]:
    p = tokenizer(tokenizer.apply_chat_template(prompt_messages(r["observation"]), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False), add_special_tokens=False)["input_ids"]
    f = tokenizer(tokenizer.apply_chat_template(full_messages(r["observation"], r["action"]), tools=PROMPT_TOOLS, tokenize=False), add_special_tokens=False)["input_ids"]
    lengths.append(len(f))
    answers.append(len(f) - len(p))
print(f"tokens per example: mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)}; "
      f"answer tokens: mean {sum(answers) / len(answers):.1f}, max {max(answers)}")
print(f"{len(rows)} training examples -> about {len(rows) * sum(lengths) / len(lengths) / 1e6:.1f}M tokens per epoch")
