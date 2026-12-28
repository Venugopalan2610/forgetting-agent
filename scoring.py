# Faster answer scoring for code exposure (log-likelihood of each answer after a screen).
#
# night.py's answer_logprobs runs the whole screen (~460 tokens) through the model
# once per answer: 201 times for 1 code + 200 references. Every answer shares the
# same screen and the same start of the answer (e.g. 'open_vault("'), and they
# differ only in the last few tokens. Here the shared part runs once, its
# attention cache is kept, and only the differing tokens run per answer.
#
# Same quantity as night.py's answer_logprobs (sum of log-probabilities of all
# answer tokens), computed in fp32. check_score_cache.py compares the two.

import copy

import torch

from agent_task import PROMPT_TOOLS, full_messages, prompt_messages

CHUNK = 64   # tails scored at once from one copy of the cache


def answer_token_ids(tokenizer, screen, answers):
    """Token ids of the screen prompt, and of each answer after it (through the end of the turn)."""
    prompt = tokenizer.apply_chat_template(prompt_messages(screen), tools=PROMPT_TOOLS,
                                           add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = []
    for a in answers:
        full = tokenizer.apply_chat_template(full_messages(screen, a), tools=PROMPT_TOOLS, tokenize=False)
        ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        assert ids[:len(prompt_ids)] == prompt_ids, "answer does not start with the prompt"
        answer_ids.append(ids[len(prompt_ids):])
    return prompt_ids, answer_ids


def score_tails(model, prefix_ids, tails, device):
    """Sum of log-probabilities of each tail (a list of token ids) right after prefix_ids (fp32).
    Also returns the log-probabilities over the vocabulary at every prefix position."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prefix_ids], device=device), use_cache=True)
    prefix_cache = out.past_key_values
    prefix_logp = torch.log_softmax(out.logits[0].float(), dim=-1)
    next_logp = prefix_logp[-1]          # predicts the first tail token

    # Tails are padded on the right; padding comes after the real tokens, so with
    # causal attention it cannot change them, and its outputs are ignored.
    results = []
    for start in range(0, len(tails), CHUNK):
        chunk = tails[start:start + CHUNK]
        width = max(len(t) for t in chunk)
        tail_tensor = torch.tensor([t + [0] * (width - len(t)) for t in chunk], device=device)
        cache = copy.deepcopy(prefix_cache)
        cache.batch_repeat_interleave(len(chunk))
        positions = torch.arange(len(prefix_ids), len(prefix_ids) + width, device=device)
        with torch.no_grad():
            logits = model(input_ids=tail_tensor, past_key_values=cache, use_cache=True,
                           position_ids=positions[None, :].expand(len(chunk), -1),
                           cache_position=positions).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        for row, t in enumerate(chunk):
            total = next_logp[t[0]].item()
            for k in range(1, len(t)):
                total += logp[row, k - 1, t[k]].item()
            results.append(total)
    return results, prefix_logp


def answer_logprobs_cached(model, tokenizer, screen, answers, device):
    """Sum of log-probabilities of each answer's tokens after this screen (fp32).
    Same numbers as night.py's answer_logprobs."""
    sums, _ = answer_logprobs_split(model, tokenizer, screen, answers, device)
    return sums


def answer_logprobs_split(model, tokenizer, screen, answers, device):
    """As answer_logprobs_cached, plus the log-probability of the start every answer
    shares (e.g. 'open_vault("'), which is the "verb routing" part."""
    prompt_ids, answer_ids = answer_token_ids(tokenizer, screen, answers)
    # The longest token run that every answer starts with.
    shared = 0
    while all(len(a) > shared for a in answer_ids) and len(set(a[shared] for a in answer_ids)) == 1:
        shared += 1
    prefix_ids = prompt_ids + answer_ids[0][:shared]
    tail_sums, prefix_logp = score_tails(model, prefix_ids, [a[shared:] for a in answer_ids], device)
    shared_sum = 0.0
    for k in range(shared):
        shared_sum += prefix_logp[len(prompt_ids) - 1 + k, answer_ids[0][k]].item()
    return [shared_sum + s for s in tail_sums], shared_sum
