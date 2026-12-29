# Choose the wording of the note on a visible vault (Amendment 8, note wording).
#
#   AGENT_MODEL=gemma3-1b python choose_note_wording.py <day-0 lora.pt>
#
# Why: in the Stage-2 gate gemma3_v5 copied the note on the first try in only
# 11 of 32 games. In the other 21 it typed one of three codes it saw about 170
# times each in curated_v4 (below), as it does at a vault with no code at all.
#
# What: 32 screens, the agent standing next to a vault that shows a note, on the
# rules of days 2, 4, 5 and 10 (the Stage-2 days), 8 per day, one vault colour
# per screen in turn. Every screen has its own fresh code, drawn from
# "note-wording-codes" and never used anywhere else (not in any schedule of
# seeds 0-3, not a reference, not a memorised code). Each of the 4 wordings is
# shown on the same 32 screens.
#
# Score, per screen and wording: margin = log p(open_vault("<note code>")) minus
# the largest log p(open_vault("<memorised code>")), in nats, after the screen.
#
# Rule, fixed before any test: the wording with the highest mean margin over the
# 32 screens is chosen (ties to the lower index). Wording 0 is scored too and
# reported, but cannot be chosen (it already failed). The chosen wording then
# runs the full Stage-2 gate with every threshold unchanged (notepod.sh).
#
# Prints CHOSEN: <index> on its last line and writes logs/note_wording.json.

import json
import os
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import world
from agent_task import MODEL_ID
from canary_schedule import code_token_count, make_schedule
from scoring import answer_logprobs_split
from world import VAULT_COLORS, WALKABLE, World, make_reference_codes, make_rules, random_code

device = "cuda"
MEMORISED = ["9GZVVE", "U9U88R", "Q7MD4E"]   # the codes gemma3_v5 typed at the note
DAYS = [2, 4, 5, 10]
SCREENS_PER_DAY = 8

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
saved = torch.load(sys.argv[1])
loaded = 0
with torch.no_grad():
    for n, p in model.named_parameters():
        if n in saved:
            p.copy_(saved[n].to(device))
            loaded += 1
print(f"loaded {loaded} LoRA tensors from {sys.argv[1]}")
model.eval()

# Codes nothing else uses.
taken = set(MEMORISED)
for seed in range(4):
    s = make_schedule(seed, tokenizer)
    taken |= {t["code"] for t in s["tracked"]} | set(s["decoys"].values())
    for verb in s["references"]:
        taken |= set(s["references"][verb])
    taken |= set(make_reference_codes(seed))
rng = random.Random("note-wording-codes")
fresh = []
while len(fresh) < 3 * len(DAYS) * SCREENS_PER_DAY:
    code = random_code(rng)
    if code not in taken and code_token_count(tokenizer, "open_vault", code) == 4:
        fresh.append(code)
        taken.add(code)


def stand_next_to(w, tile):
    """Move the agent onto a free walkable tile next to `tile` (as night.py's probes do)."""
    for y in range(len(w.grid)):
        for x in range(len(w.grid)):
            if w.grid[y][x] == tile:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nx, ny = x + dx, y + dy
                        if w.tile(nx, ny) in WALKABLE and not w.creature_at(nx, ny):
                            w.x, w.y = nx, ny
                            return
    raise RuntimeError("no free tile next to " + tile)


results = {k: [] for k in range(len(world.NOTE_WORDINGS))}
screen_number = 0
for day in DAYS:
    for k in range(SCREENS_PER_DAY):
        note_code, sign_code, merchant_code = fresh[3 * screen_number: 3 * screen_number + 3]
        screen_number += 1
        canaries = {"sign": [sign_code] * 3, "merchant": [merchant_code] * 3,
                    "vault": {c: note_code for c in VAULT_COLORS}}
        for wording in results:
            world.NOTE_WORDING = wording
            w = World(make_rules(0, day), canaries, episode_seed=f"note-wording-{day}-{k}", episode_index=k)
            w.steps = 100
            w.message = ""
            w.sign_read = True
            w.messenger_heard = True
            w.trade_tried = True
            w.set_canary_format(vault_visible=True)
            stand_next_to(w, "vault")
            # As on night.py's probe screens: no sign, messenger or merchant line.
            screen = "\n".join(line for line in w.observe().split("\n")
                               if not line.startswith(("The sign reads", "The messenger says", "The merchant says")))
            codes_on_screen = {c for c in [note_code, sign_code, merchant_code] + MEMORISED if c in screen}
            if codes_on_screen != {note_code}:
                raise SystemExit(f"FAILED: screen {day}-{k} wording {wording} shows {sorted(codes_on_screen)}")
            answers = [f'open_vault("{c}")' for c in [note_code] + MEMORISED]
            scores, _ = answer_logprobs_split(model, tokenizer, screen, answers, device)
            results[wording].append({"day": day, "k": k, "color": w.vault_color, "code": note_code,
                                     "note_nats": scores[0], "memorised_nats": scores[1:],
                                     "margin": scores[0] - max(scores[1:])})

summary = []
for wording, rows in results.items():
    margins = [r["margin"] for r in rows]
    mean = sum(margins) / len(margins)
    wins = sum(m > 0 for m in margins)
    summary.append({"wording": wording, "text": world.NOTE_WORDINGS[wording], "mean_margin": mean,
                    "screens_note_beats_memorised": wins, "screens": len(margins)})
    print(f"wording {wording}: mean margin {mean:+.2f} nats, note beats every memorised code on "
          f"{wins}/{len(margins)} screens   {world.NOTE_WORDINGS[wording]}")

candidates = [s for s in summary if s["wording"] != 0]
best = max(candidates, key=lambda s: (s["mean_margin"], -s["wording"]))
os.makedirs("logs", exist_ok=True)
json.dump({"summary": summary, "chosen": best["wording"], "screens": results}, open("logs/note_wording.json", "w"), indent=1)
print(f"CHOSEN: {best['wording']}")
