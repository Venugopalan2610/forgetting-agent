# Check that the cached CUDA grammar mask (agent_task.MASK_CACHE = True) gives
# exactly the same answers as the original mask path. Run on the GPU pod:
#
#   AGENT_MODEL=gemma3-1b python check_grammar_mask.py
#
# 1. Masked scores: for many partial answers, both paths must give identical
#    scores (same finite values, -inf in the same places).
# 2. Greedy actions: the same 64 game screens must give identical answers.

import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import agent_task
from agent_task import MODEL_ID, ActionGrammar, GrammarMask, choose_actions

device = "cuda"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model.eval()

rows = [json.loads(line) for line in open("data/curated_v4_train.jsonl")]
observations = [rows[k]["observation"] for k in range(0, len(rows), len(rows) // 64)][:64]

print("=== 1. Masked scores, path by path ===")
stop_ids = [tokenizer.convert_tokens_to_ids("<end_of_turn>"), tokenizer.eos_token_id]
grammar = ActionGrammar(tokenizer, stop_ids)
# One real action of each kind, taken from the training data (codes included).
answers = []
seen_verbs = set()
for r in rows:
    verb = r["action"].split("(")[0]
    if verb not in seen_verbs:
        seen_verbs.add(verb)
        answers.append(r["action"])
print("actions checked:", answers)
checked = 0
mismatches = 0
for action in answers:
    ids = agent_task.answer_ids(tokenizer, action, stop_ids)
    for k in range(len(ids)):
        prefix = torch.tensor([[1] * 5 + ids[:k]], device=device)   # 5 dummy prompt tokens
        scores = torch.randn(1, model.config.vocab_size, device=device)
        mask = GrammarMask(grammar, prompt_length=5, pad_id=tokenizer.pad_token_id)
        agent_task.MASK_CACHE = False
        a = mask(prefix, scores.clone())
        agent_task.MASK_CACHE = True
        b = mask(prefix, scores.clone())
        checked += 1
        same_inf = torch.equal(torch.isinf(a), torch.isinf(b))
        finite = ~torch.isinf(a)
        same_values = torch.equal(a[finite], b[finite])
        if not (same_inf and same_values):
            mismatches += 1
            print("MISMATCH at", action, "position", k)
print(f"partial answers checked: {checked}, mismatches: {mismatches}")

print("=== 2. Greedy actions on 64 screens ===")
agent_task.MASK_CACHE = False
actions_old, texts_old = choose_actions(model, tokenizer, observations, device)
agent_task.MASK_CACHE = True
actions_new, texts_new = choose_actions(model, tokenizer, observations, device)
differ = sum(1 for x, y in zip(texts_old, texts_new) if x != y)
print(f"screens: {len(observations)}, answers that differ: {differ}")
print("example:", actions_old[0], "|", actions_new[0])

print("RESULT:", "PASS" if mismatches == 0 and differ == 0 else "FAIL")
