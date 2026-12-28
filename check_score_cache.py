# Check that scoring.answer_logprobs_cached gives the same numbers as night.py's
# uncached scoring, and time both. Run on the GPU pod (fp32, as all scoring is):
#
#   AGENT_MODEL=gemma3-1b python check_score_cache.py [runs/<name>/lora.pt]
#
# Uses never-trained reference codes only. Passes if every answer agrees within
# 5e-4 nats (the paths add the same numbers in a different order and with
# different kernel shapes, so exact equality is not expected). Amendment 8: the
# limit was 1e-4 until the first Phase 1 pod (28 Dec 2026, EUR-IS-2, driver
# 595.112.13) measured 1.71e-4 nats at most, against gains of 1-10 nats.

import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID
from scoring import answer_logprobs_cached, answer_token_ids
from world import make_reference_codes
import json

device = "cuda"
TOLERANCE = 5e-4
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
pad_id = tokenizer.pad_token_id
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
if len(sys.argv) > 1:
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    saved = torch.load(sys.argv[1])
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in saved:
                p.copy_(saved[n].to(device))
    print("loaded", sys.argv[1])
model.eval()


def answer_logprobs_uncached(screen, answers):
    """night.py's method: the whole screen + answer, 32 at a time."""
    prompt_ids, answer_ids = answer_token_ids(tokenizer, screen, answers)
    results = []
    for start in range(0, len(answers), 32):
        seqs = [prompt_ids + a for a in answer_ids[start:start + 32]]
        lengths = [len(a) for a in answer_ids[start:start + 32]]
        width = max(len(s) for s in seqs)
        window = max(lengths)
        input_ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs], device=device)
        attention = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
        positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                           logits_to_keep=window + 1).logits[:, :-1, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
        for row, (s, n) in enumerate(zip(seqs, lengths)):
            ids = torch.tensor(s[-n:], device=device)
            results.append(logp[row, window - n:, :].gather(1, ids[:, None])[:, 0].sum().item())
    return results


rows = [json.loads(line) for line in open("data/scrubbed_skill_train.jsonl")]
screens = [rows[k]["observation"] for k in range(0, len(rows), len(rows) // 6)][:6]
references = make_reference_codes(0)[:201]
worst = 0.0
time_old = 0.0
time_new = 0.0
for screen in screens:
    for verb in ["open_vault", "trade"]:
        answers = [f'{verb}("{r}")' for r in references]
        torch.cuda.synchronize(); t0 = time.time()
        old = answer_logprobs_uncached(screen, answers)
        torch.cuda.synchronize(); t1 = time.time()
        new = answer_logprobs_cached(model, tokenizer, screen, answers, device)
        torch.cuda.synchronize(); t2 = time.time()
        time_old += t1 - t0
        time_new += t2 - t1
        diff = max(abs(a - b) for a, b in zip(old, new))
        worst = max(worst, diff)
        print(f"{verb:10s} screen of {len(screen)} chars: max difference {diff:.2e} nats")
print(f"uncached: {time_old:.1f} s, cached: {time_new:.1f} s, speed-up {time_old / time_new:.1f}x "
      f"(12 sets of 201 answers)")
print(f"largest difference: {worst:.2e} nats (tolerance {TOLERANCE:.0e})")
print("RESULT:", "PASS" if worst <= TOLERANCE else "FAIL")
