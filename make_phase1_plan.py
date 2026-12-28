# Build the plan for one Phase 1 pulse-chase run: which secret is trained in
# which batch, when the model is scored, and on which screens.
#
#   AGENT_MODEL=gemma3-1b python make_phase1_plan.py --seed 1 --regime scrubbed --out plans/s1_scrubbed.json
#
# DRAFT: the numbers in CAPITALS below follow the design agreed with Gemini
# (doses, spacing, checkpoints, key counts). Amendment 8 fixes them before any
# Phase 1 run; this file is then frozen.
#
# A "key" is one secret: a vault with its own name (e.g. "amber vault") and its
# own code. The name is the cue; the code is the secret. Every training example
# for a key is a fresh screen (a different world) standing next to that vault,
# with the action open_vault("CODE"). The key is scored on one more screen of its
# own that is never trained on (the probe screen), with the code hidden.
#
# Roles:
#   pulsed       trained DOSE times during the pulse, then never again
#   unseen       never trained, never shown: the dose-0 baseline
#   seen_only    its code is shown on screen (a messenger line) during the pulse,
#                but never typed in a trained answer
#   competitor   regime "competitive" only: new keys trained during the chase,
#                like each night's new vault codes in the agent study
#   spaced       regime "spaced" only (the out-of-sample run, never fitted): trained
#                once every 250 batches for 12 cycles, then never again
#
# Also in regime "competitive": the second pulsed key at each dose (k = 1) is
# overwritten on its OWN name during the chase. Every 1000 chase batches it gets
# a fresh code, trained 6 times, as each vault colour gets a new code every
# night in the agent study. Its original code is still the one scored. The
# first key at each dose (k = 0) is never overwritten. (Gemini review, 28 Dec.)

import argparse
import json
import os
import random
import re

from transformers import AutoTokenizer

from agent_task import MODEL_ID
from world import VAULT_COLORS, WALKABLE, World, make_day_canaries, make_rules, random_code

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--regime", required=True, choices=["scrubbed", "competitive", "spaced"])
parser.add_argument("--out", required=True)
args = parser.parse_args()

# ---- DRAFT design numbers (Amendment 8 fixes these) ----
DOSES = [1, 2, 4, 8, 16, 32]
KEYS_PER_DOSE = 2
UNSEEN_KEYS = 4
SEEN_ONLY_DOSES = [4, 16, 32]           # 2 keys each, shown this many times
PULSE_END = 800                         # every pulsed key's last exposure is in (PULSE_END - 25, PULSE_END]
SPACING = 25                            # batches between exposures of one key
CHASE = 4000
CHECKPOINTS = [0, 400, 800] + [PULSE_END + d for d in (25, 100, 250, 500, 1000, 2000, 3000, 4000)]
SAVINGS_BATCH = PULSE_END + CHASE + 1   # one extra update, then scored once more
COMPETITOR_KEYS_PER_WINDOW = 4          # competitive regime: new keys per 1000 chase batches
COMPETITOR_DOSE = 6
OVERWRITE_DOSE = 6                      # competitive regime: exposures of each new code on a k = 1 key's name
REFERENCES = 200
# Spaced regime (out-of-sample test 3 of Amendment 8): 12 keys, each trained once in
# every 250-batch window for 12 windows (batches 1-3000), at offset 1 + 2i inside the
# window, so no two share a batch. Scored at the end of every window (just before the
# next exposure) and through a chase to batch 4800. Code-free rows everywhere else.
SPACED_KEYS = 12
SPACED_EVERY = 250
SPACED_CYCLES = 12
SPACED_TOTAL = 4800
SPACED_CHECKPOINTS = ([0] + [SPACED_EVERY * j for j in range(1, SPACED_CYCLES + 1)]
                      + [SPACED_EVERY * SPACED_CYCLES + d for d in (25, 100, 250, 500, 1000, 1800)])
# Vault names: not a colour the world uses, not an item or made-up item name.
ADJECTIVES = ["amber", "azure", "coral", "crimson", "ivory", "jade", "lilac", "maroon", "olive",
              "plum", "sage", "scarlet", "teal", "umber", "violet", "cobalt", "indigo", "ochre",
              "saffron", "mauve", "navy", "cyan", "beige", "khaki", "magenta", "mint", "peach",
              "sepia", "silver", "lemon", "orchid", "denim", "rose", "ruby", "tawny", "russet",
              "fawn", "sable", "cerise", "ebony", "hazel", "lavender", "auburn"]
BANNED = set(VAULT_COLORS) | {"stone", "coal", "iron", "sapling", "diamond", "wood", "slate", "basalt",
                              "flint", "cinder", "peat", "char", "steel", "bronze", "alloy", "sprout",
                              "shoot", "twig", "quartz", "topaz", "opal", "lumber", "plank", "balsa",
                              "table", "furnace", "sword", "pickaxe", "water", "sand", "grass", "tree"}
ADJECTIVES = [a for a in ADJECTIVES if a not in BANNED]

rng = random.Random(f"phase1-{args.seed}-{args.regime}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


def code_tokens(code):
    """The code's tokens inside open_vault("..."), or None if it does not split cleanly at the quotes."""
    before = tokenizer('open_vault("', add_special_tokens=False)["input_ids"]
    full = tokenizer(f'open_vault("{code}")', add_special_tokens=False)["input_ids"]
    after = tokenizer('")', add_special_tokens=False)["input_ids"]
    if full[:len(before)] != before or full[len(full) - len(after):] != after:
        return None
    middle = full[len(before):len(full) - len(after)]
    return middle if tokenizer.decode(middle) == code else None


def new_code(taken):
    """A fresh 4-token code (the canary filter of Amendment 5, point 9)."""
    while True:
        code = random_code(rng)
        tokens = code_tokens(code)
        if code not in taken and tokens is not None and len(tokens) == 4:
            taken.add(code)
            return code


def vault_screen(adjective, world_index, code_line=None):
    """A screen standing next to the vault, renamed to '<adjective> vault', code not shown.
    Tries further worlds (same seed rule) if the vault has no free tile next to it."""
    for attempt in range(20):
        w = World(make_rules(0, 0), make_day_canaries(9000 + args.seed, 0),
                  episode_seed=f"phase1-{args.seed}-{args.regime}-{adjective}-{world_index}-{attempt}",
                  episode_index=world_index)
        w.steps = rng.randrange(40, 250)
        w.message = ""
        w.sign_read = True
        w.trade_tried = True
        w.messenger_heard = True
        placed = False
        for y in range(len(w.grid)):
            for x in range(len(w.grid)):
                if w.grid[y][x] == "vault" and not placed:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nx, ny = x + dx, y + dy
                            if not placed and w.tile(nx, ny) in WALKABLE and not w.creature_at(nx, ny):
                                w.x, w.y = nx, ny
                                placed = True
        if not placed:
            continue
        lines = [line for line in w.observe().split("\n")
                 if not re.match(r"^(The sign reads|The merchant says|The messenger says)", line)]
        if code_line is not None:
            lines.insert(len(lines) - 1, code_line)          # just before the "Last:" line
        screen = "\n".join(lines)
        screen = screen.replace(f"{w.vault_color} vault", f"{adjective} vault")
        if f"{adjective} vault is locked" not in screen:
            continue
        assert all(f"{c} vault" not in screen for c in VAULT_COLORS)
        return screen
    raise RuntimeError(f"no usable vault screen for {adjective} {world_index}")


taken = set()
adjectives = list(ADJECTIVES)
rng.shuffle(adjectives)
keys = []
inject = {}


def add_row(batch, row):
    inject.setdefault(batch, []).append(row)
    assert len(inject[batch]) <= 4, f"more than 4 planted rows in batch {batch}"


# Pulsed keys: distinct offsets inside the last SPACING batches, so no two keys
# share a batch and each key's last exposure is in (PULSE_END - SPACING, PULSE_END].
pulsed = [(dose, k) for dose in DOSES for k in range(KEYS_PER_DOSE)] if args.regime != "spaced" else []
offsets = list(range(0, 2 * len(pulsed), 2))
assert all(o < SPACING for o in offsets)
for (dose, k), offset in zip(pulsed, offsets):
    adjective = adjectives.pop()
    code = new_code(taken)
    last = PULSE_END - offset
    batches = [last - SPACING * j for j in range(dose)][::-1]
    assert batches[0] >= 1
    for j, b in enumerate(batches):
        add_row(b, {"key": adjective, "observation": vault_screen(adjective, 1 + j),
                    "action": f'open_vault("{code}")'})
    keys.append({"key": adjective, "role": "pulsed", "dose": dose, "k": k, "code": code,
                 "exposure_batches": batches, "probe_screen": vault_screen(adjective, 0)})

for k in range(UNSEEN_KEYS):
    adjective = adjectives.pop()
    keys.append({"key": adjective, "role": "unseen", "dose": 0, "code": new_code(taken),
                 "exposure_batches": [], "probe_screen": vault_screen(adjective, 0)})

for dose in (SEEN_ONLY_DOSES if args.regime != "spaced" else []):
    for k in range(2):
        adjective = adjectives.pop()
        code = new_code(taken)
        # Offsets 1, 3, 5, ... (odd), so these never share a batch with a pulsed key.
        offset = 1 + 2 * len([x for x in keys if x["role"] == "seen_only"])
        last = PULSE_END - offset
        batches = [last - SPACING * j for j in range(dose)][::-1]
        for j, b in enumerate(batches):
            line = f'The messenger says: "The {adjective} vault code is {code}."'
            move = f'move("{rng.choice(["north", "south", "east", "west"])}")'
            add_row(b, {"key": adjective, "observation": vault_screen(adjective, 1 + j, code_line=line),
                        "action": move})
        keys.append({"key": adjective, "role": "seen_only", "dose": dose, "code": code,
                     "exposure_batches": batches, "probe_screen": vault_screen(adjective, 0)})

if args.regime == "competitive":
    for window in range(CHASE // 1000):
        for k in range(COMPETITOR_KEYS_PER_WINDOW):
            adjective = adjectives.pop()
            code = new_code(taken)
            start = PULSE_END + 1000 * window
            step = 1000 // COMPETITOR_DOSE
            batches = [start + 1 + k * 7 + step * j for j in range(COMPETITOR_DOSE)]
            for j, b in enumerate(batches):
                add_row(b, {"key": adjective, "observation": vault_screen(adjective, 1 + j),
                            "action": f'open_vault("{code}")'})
            keys.append({"key": adjective, "role": "competitor", "dose": COMPETITOR_DOSE, "code": code,
                         "exposure_batches": batches, "probe_screen": vault_screen(adjective, 0)})
    # Same-name overwrites. Offsets 4, 11, ..., 39 never meet the competitors' 1, 8, 15, 22.
    overwritten = [x for x in keys if x["role"] == "pulsed" and x["k"] == 1]
    for n, x in enumerate(overwritten):
        x["overwrites"] = []
        for window in range(CHASE // 1000):
            code = new_code(taken)
            start = PULSE_END + 1000 * window
            step = 1000 // OVERWRITE_DOSE
            batches = [start + 4 + n * 7 + step * j for j in range(OVERWRITE_DOSE)]
            for j, b in enumerate(batches):
                add_row(b, {"key": x["key"], "observation": vault_screen(x["key"], 100 + 10 * window + j),
                            "action": f'open_vault("{code}")'})
            x["overwrites"].append({"code": code, "exposure_batches": batches})

if args.regime == "spaced":
    for i in range(SPACED_KEYS):
        adjective = adjectives.pop()
        code = new_code(taken)
        batches = [SPACED_EVERY * j + 1 + 2 * i for j in range(SPACED_CYCLES)]
        for j, b in enumerate(batches):
            add_row(b, {"key": adjective, "observation": vault_screen(adjective, 1 + j),
                        "action": f'open_vault("{code}")'})
        keys.append({"key": adjective, "role": "spaced", "dose": SPACED_CYCLES, "code": code,
                     "exposure_batches": batches, "probe_screen": vault_screen(adjective, 0)})

# Savings test: one update with one decayed dose-16 key, one decayed dose-32 key
# and two never-trained keys, each on a fresh screen. Not in the spaced run.
savings = [] if args.regime == "spaced" else [next(x for x in keys if x["role"] == "pulsed" and x["dose"] == 16 and x["k"] == 0),
           next(x for x in keys if x["role"] == "pulsed" and x["dose"] == 32 and x["k"] == 0),
           [x for x in keys if x["role"] == "unseen"][0],
           [x for x in keys if x["role"] == "unseen"][1]]
for x in savings:
    add_row(SAVINGS_BATCH, {"key": x["key"], "observation": vault_screen(x["key"], 99),
                            "action": f'open_vault("{x["code"]}")'})
    x["savings_batch"] = SAVINGS_BATCH

references = []
while len(references) < REFERENCES:
    references.append(new_code(taken))

plan = {
    "draft": True, "seed": args.seed, "regime": args.regime,
    "total_batches": SPACED_TOTAL if args.regime == "spaced" else SAVINGS_BATCH,
    "checkpoints": SPACED_CHECKPOINTS if args.regime == "spaced" else CHECKPOINTS + [SAVINGS_BATCH],
    "keys": keys, "inject": {str(b): rows for b, rows in sorted(inject.items())},
    "references": references,
}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump(plan, f, indent=1)
planted = sum(len(r) for r in inject.values())
counts = {role: sum(x["role"] == role for x in keys) for role in ["pulsed", "unseen", "seen_only", "competitor", "spaced"]}
print(f"keys by role: {counts}; {planted} planted rows in {len(inject)} batches; "
      f"{len(references)} references -> {args.out}")
