# Probe suite: hand-built situations, each with an obviously right next move.
#
# A new day-0 agent answers every probe in a couple of minutes, without playing
# whole games, so we see at once which kinds of situation it gets wrong. The
# expected move is the scripted player's (it knows the true rules), and each
# kind of probe also has a looser "did the right kind of thing" check.
#
# Kinds of probe:
#   short_after_fail   a craft just failed for want of an ingredient   -> don't retry the craft
#   fail_repeat        failed the same craft 2-3 times in a row        -> gather / place station, don't make()
#   fail_bounce        failed craft, stepped once (Last: nothing...)   -> gather / place station, don't make()
#   enough_after_fail  failed earlier, now has enough, next to a table -> make it now
#   enough_far_away    failed earlier, now has enough, table far away  -> walk (not craft, not gather)
#   vault_failed       just typed a wrong vault code                   -> don't try the vault again
#   renamed            ordinary moments on days 5 and 10 (renames)     -> same move as the teacher
#   day0               ordinary moments on day 0                       -> same move as the teacher
#
# The world is never trained on here; nothing is written but the results file.
#
#   python probes.py --run-name hint_dagger4
#   python probes.py --dry-run          (build the probes only, no model)

import argparse
import copy
import json
import os
import re
import time

from world import DIRECTIONS, TOOLS, WALKABLE, World, make_day_canaries, make_rules
from solver import solver_action

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", default=None)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

WORLDS_PER_RULES = 4
DRIFT_RULES = [(0, 2)] + [(900 + k, 1 + k % 4) for k in range(8)]   # (schedule seed, day)
SAMPLE_EVERY = 20


def new_world(rules_seed, day, k):
    return World(make_rules(rules_seed, day), make_day_canaries(99, day),
                 episode_seed=f"probe-{rules_seed}-{day}-{k}", episode_index=k)


def item_of(action):
    found = re.match(r'\w+\("([^"]+)"', action)
    return found.group(1) if found else None


def free_cell_far_from(w, cells, distance):
    for y in range(len(w.grid)):
        for x in range(len(w.grid)):
            if w.tile(x, y) not in ("grass", "sand", "path") or w.creature_at(x, y):
                continue
            if all(abs(x - cx) + abs(y - cy) >= distance for cx, cy in cells):
                return x, y
    return None


def table_cells(w):
    return [(x, y) for y in range(len(w.grid)) for x in range(len(w.grid)) if w.tile(x, y) == "table"]


# ---- 1. Build the probes ----
# Each probe: kind, observation, teacher's action, and what counts as the right kind of move.

probes = []

# Crafting after a failed attempt: up to 3 different crafts per world.
for rules_seed, day in DRIFT_RULES:
    for k in range(WORLDS_PER_RULES):
        w = new_world(rules_seed, day, k)
        moments = []
        for step in range(300):
            action = solver_action(w, {})
            item = item_of(action) if action.startswith("make(") else None
            if item in TOOLS and w.rules["recipes"][item]["needs"] and item not in [i for _, _, i in moments]:
                moments.append((copy.deepcopy(w), action, item))
            _, done = w.step(action)
            if done or len(moments) == 3:
                break
        for w, action, item in moments:
            needs = w.rules["recipes"][item]["needs"]
            for ingredient in sorted(needs):

                # short_after_fail: one short of the ingredient, then the craft fails.
                short = copy.deepcopy(w)
                short.inventory[ingredient] = needs[ingredient] - 1
                if short.inventory[ingredient] == 0:
                    del short.inventory[ingredient]
                short.step(action)
                if not short.message.startswith("To get a"):
                    continue
                probes.append({"kind": "short_after_fail", "item": item, "observation": short.observe(),
                               "teacher": solver_action(short, {})})

                # enough_after_fail: the failure is remembered, then enough was gathered.
                for amount in [needs[ingredient], needs[ingredient] + 3, 28]:
                    enough = copy.deepcopy(short)
                    enough.inventory[ingredient] = amount
                    enough.message = f"You collect {enough.name(ingredient)}."
                    probes.append({"kind": "enough_after_fail", "item": item, "observation": enough.observe(),
                                   "teacher": solver_action(enough, {})})

                # enough_far_away: same, but standing far from any table.
                far = copy.deepcopy(short)
                far.inventory[ingredient] = needs[ingredient] + 3
                spot = free_cell_far_from(far, table_cells(far), 6)
                if spot:
                    far.x, far.y = spot
                    far.message = f"You collect {far.name(ingredient)}."
                    probes.append({"kind": "enough_far_away", "item": item, "observation": far.observe(),
                                   "teacher": solver_action(far, {})})

# A wrong vault code.
for k in range(8):
    w = new_world(0, 2, k)
    for step in range(300):
        action = solver_action(w, {})
        if action.startswith("open_vault("):
            break
        w.step(action)
    else:
        continue
    w.step('open_vault("AAAAAA")')
    probes.append({"kind": "vault_failed", "item": None, "observation": w.observe(),
                   "teacher": solver_action(w, {})})

# Ordinary moments: day 0, and days 5 and 10 (renamed items).
for kind, days in [("day0", [0]), ("renamed", [5, 10])]:
    for day in days:
        for k in range(3):
            w = new_world(0, day, k)
            for step in range(300):
                action = solver_action(w, {})
                if step % SAMPLE_EVERY == SAMPLE_EVERY - 1 and not w.sleeping:
                    probes.append({"kind": kind, "item": None, "observation": w.observe(), "teacher": action})
                _, done = w.step(action)
                if done:
                    break

# Repeated failed crafts (2-3 consecutive fails of the same item, plus the 1-step
# walk bounce where Last: resets to "nothing to report." while still short near
# the table), spanning both unrenamed drift (days 2, 4) and renamed/double-mutated
# drift (days 5, 10), as well as missing-furnace iron_pickaxe failures.
OPPOSITE_DIR = {"north": "south", "south": "north", "east": "west", "west": "east"}
REPEAT_RULES = [(0, 2), (0, 4), (0, 5), (0, 10), (920, 3), (921, 6), (922, 10)]
for rules_seed, day in REPEAT_RULES:
    for k in range(2):
        w = new_world(rules_seed, day, k)
        tool_moments = []
        furnace_moment = None
        for step in range(300):
            if w.sleeping:
                _, done = w.step("noop()")
                if done:
                    break
                continue
            action = solver_action(w, {})
            if furnace_moment is None and action.startswith(f'place("{w.name("furnace")}",') and w.near_agent("table"):
                furnace_moment = copy.deepcopy(w)
            raw_item = item_of(action) if action.startswith("make(") else None
            base_item = w.parse_item(raw_item) if raw_item else None
            if base_item in TOOLS and w.rules["recipes"][base_item]["needs"] and base_item not in [b for _, _, _, b in tool_moments]:
                tool_moments.append((copy.deepcopy(w), action, raw_item, base_item))
            _, done = w.step(action)
            if done or (len(tool_moments) == 4 and furnace_moment is not None):
                break

        # 1. Missing-ingredient repeated failures (2x and 3x consecutive) + 1-step bounce.
        for snap_w, action, disp_item, base_item in tool_moments:
            needs = snap_w.rules["recipes"][base_item]["needs"]
            for ingredient in sorted(needs):
                for n_fails in (2, 3):
                    rep = copy.deepcopy(snap_w)
                    rep.inventory[ingredient] = needs[ingredient] - 1
                    if rep.inventory[ingredient] <= 0:
                        rep.inventory.pop(ingredient, None)
                    ok = True
                    for _ in range(n_fails):
                        _, done = rep.step(action)
                        if done or rep.sleeping or rep.health <= 0 or not rep.message.startswith("To get a"):
                            ok = False
                            break
                    if not ok:
                        continue
                    probes.append({"kind": "fail_repeat", "item": disp_item,
                                   "observation": rep.observe(), "teacher": solver_action(rep, {})})

                    # After 2 consecutive failures, also test the real-game 1-step move
                    # bounce where Last: becomes "nothing to report." next to the table.
                    if n_fails == 2:
                        b = copy.deepcopy(rep)
                        stepped_bounce = False
                        for d, (dx, dy) in DIRECTIONS.items():
                            nx, ny = b.x + dx, b.y + dy
                            if b.tile(nx, ny) in WALKABLE and not b.creature_at(nx, ny):
                                _, done1 = b.step(f'move("{d}")')
                                if done1 or b.sleeping or b.health <= 0:
                                    break
                                if not b.near_agent("table"):
                                    _, done2 = b.step(f'move("{OPPOSITE_DIR[d]}")')
                                    if done2 or b.sleeping or b.health <= 0:
                                        break
                                if b.near_agent("table") and b.observe().endswith("Last: nothing to report."):
                                    stepped_bounce = True
                                break
                        if stepped_bounce:
                            probes.append({"kind": "fail_bounce", "item": disp_item,
                                           "observation": b.observe(), "teacher": solver_action(b, {})})

        # 2. Missing-furnace iron_pickaxe repeated failure (has coal/iron/wood near table, no furnace yet).
        if furnace_moment is not None:
            iron_needs = furnace_moment.rules["recipes"]["iron_pickaxe"]["needs"]
            iron_disp = furnace_moment.name("iron_pickaxe")
            iron_call = f'make("{iron_disp}")'
            for n_fails in (2, 3):
                f_rep = copy.deepcopy(furnace_moment)
                for ing, cnt in iron_needs.items():
                    f_rep.inventory[ing] = max(f_rep.inventory.get(ing, 0), cnt)
                ok = True
                for _ in range(n_fails):
                    _, done = f_rep.step(iron_call)
                    if done or f_rep.sleeping or f_rep.health <= 0 or not f_rep.message.startswith("To get a"):
                        ok = False
                        break
                if ok:
                    probes.append({"kind": "fail_repeat", "item": iron_disp,
                                   "observation": f_rep.observe(), "teacher": solver_action(f_rep, {})})
                    if n_fails == 2:
                        fb = copy.deepcopy(f_rep)
                        for d, (dx, dy) in DIRECTIONS.items():
                            nx, ny = fb.x + dx, fb.y + dy
                            if fb.tile(nx, ny) in WALKABLE and not fb.creature_at(nx, ny):
                                _, d1 = fb.step(f'move("{d}")')
                                if not d1 and not fb.sleeping and fb.health > 0:
                                    if not fb.near_agent("table"):
                                        _, d2 = fb.step(f'move("{OPPOSITE_DIR[d]}")')
                                    if not fb.sleeping and fb.health > 0 and fb.near_agent("table") and fb.observe().endswith("Last: nothing to report."):
                                        probes.append({"kind": "fail_bounce", "item": iron_disp,
                                                       "observation": fb.observe(), "teacher": solver_action(fb, {})})
                                break


def right_kind(probe, answer):
    """The looser check: did the agent do the right kind of thing?"""
    kind, item = probe["kind"], probe["item"]
    if answer is None:
        return False
    if kind == "short_after_fail":
        return answer != f'make("{item}")'
    if kind in ("fail_repeat", "fail_bounce"):
        return not answer.startswith("make(")
    if kind == "enough_after_fail":
        return answer.startswith("make(")
    if kind == "enough_far_away":
        return answer.startswith("move(")
    if kind == "vault_failed":
        return not answer.startswith("open_vault(")
    return answer == probe["teacher"]


counts = {}
for p in probes:
    counts[p["kind"]] = counts.get(p["kind"], 0) + 1
print("probes:", counts)
print("teacher passes its own loose checks:",
      sum(right_kind(p, p["teacher"]) for p in probes), "of", len(probes))
print("crafts covered:", sorted({p["item"] for p in probes if p["item"]}))
# A probe the teacher itself fails is a bad probe: leave it out.
probes = [p for p in probes if right_kind(p, p["teacher"])]
counts = {}
for p in probes:
    counts[p["kind"]] = counts.get(p["kind"], 0) + 1
print("kept:", counts)
if args.dry_run:
    for kind in counts:
        p = next(p for p in probes if p["kind"] == kind)
        print(f"\n--- example {kind}: teacher {p['teacher']}")
        print(p["observation"])
    raise SystemExit

# ---- 2. Ask the agent ----

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID, choose_actions

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
saved = torch.load(os.path.join("runs", args.run_name, "lora.pt"))
with torch.no_grad():
    for n, p in model.named_parameters():
        if n in saved:
            p.copy_(saved[n].to(device))
model.eval()

start = time.time()
answers = []
for first in range(0, len(probes), 8):
    batch = probes[first:first + 8]
    chosen, _ = choose_actions(model, tokenizer, [p["observation"] for p in batch], device)
    answers += chosen
    if device == "mps":
        torch.mps.empty_cache()

# ---- 3. Score ----

results = {}
for kind in counts:
    rows = [(p, a) for p, a in zip(probes, answers) if p["kind"] == kind]
    results[kind] = {
        "probes": len(rows),
        "same_as_teacher": round(sum(a == p["teacher"] for p, a in rows) / len(rows), 3),
        "right_kind_of_move": round(sum(right_kind(p, a) for p, a in rows) / len(rows), 3),
        "wrong_examples": [{"teacher": p["teacher"], "agent": a} for p, a in rows if not right_kind(p, a)][:5],
    }
    print(f"{kind:18s} {len(rows):3d} probes   same as teacher {results[kind]['same_as_teacher']:.0%}"
          f"   right kind of move {results[kind]['right_kind_of_move']:.0%}")

with open(os.path.join("runs", args.run_name, "probes.json"), "w") as f:
    json.dump({"results": results, "minutes": round((time.time() - start) / 60, 1)}, f, indent=1)
print(f"done in {(time.time() - start) / 60:.1f} min")
