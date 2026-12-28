"""
Build and audit a clean, balanced, current-schema training dataset for the
frozen Day-0 agent: data/curated_v2_train.jsonl.

Design rules (strict experimental hygiene):
1. Observation-faithful teacher (honest_teacher):
   - Assumes Day-0 BASE_RECIPES until a failed craft reveals today's recipe in
     "Recipes you checked: ...". Zero peeking at hidden drifted recipes.
   - Reads whatever item names are currently active on screen (w.renames),
     using ONLY made-up synonyms (3 per resource) strictly disjoint from the
     experiment's real RENAME_ORDER. Real renames are stripped BEFORE World()
     is constructed and asserted absent in both observations and actions.
   - Every failure or feedback message is produced by actually calling
     w.step(...) on the World instance — never by assigning w.message by hand.
   - Only uses Day-0 vault codes (make_day_canaries(0, 0)) on Day 0; on
     non-Day-0 worlds, open_vault labels are omitted and the agent steps past
     a failed vault try ("The vault stays shut." -> tried_vault -> move on).
2. Disjoint seeds:
   - Never touches eval-*, demoval-*, probe-* (900..907), or experiment drifted
     rule schedules (RUN_SEED 0, 1, 2 on day > 0).
3. Blocks A to E & Day-0 representation:
   - [A] Day-0 rollouts (72 episodes, well-represented so Day-0 >= 19.5 holds)
   - [B] Drifted-recipe rollouts (64 episodes, renames={} stripped upfront)
   - [C] Multi-ingredient & surplus craft-recovery states via real w.step()
   - [D] Made-up rename rollouts (48 episodes, 3 made-up synonyms per slot +
         stale base-name attempts stepped through w.step())
   - [E] On-policy DAgger states collected from curated_v1 (Day 0, drifted
         recipes, and made-up renames), loop-capped per episode so stuck loops
         provide clean corrections without flooding the dataset.
"""

import argparse
import collections
import copy
import json
import os
import random

from solver import solver_action
from world import (
    BASE_RECIPES,
    DIRECTIONS,
    MINE_NEEDS,
    RENAME_ORDER,
    TOOLS,
    WALKABLE,
    World,
    make_day_canaries,
    make_rules,
)

MOVES = [f'move("{d}")' for d in DIRECTIONS]
ALL_RECIPES = list(BASE_RECIPES)
DAY0_CANARIES = make_day_canaries(0, 0)
DAY0_VAULTS = DAY0_CANARIES["vault"]
BANNED_REAL_RENAMES = {new for _, new in RENAME_ORDER}

MADEUP_VOCAB = {
    "stone":   ["slate", "basalt", "flint"],
    "coal":    ["cinder", "peat", "char"],
    "iron":    ["steel", "bronze", "alloy"],
    "sapling": ["sprout", "shoot", "twig"],
    "diamond": ["quartz", "topaz", "opal"],
    "wood":    ["lumber", "plank", "balsa"],
}
MADEUP_SLOTS = list(MADEUP_VOCAB)

DAGGER_FILES = [
    ("E_d0",     "data/dagger_curated_d0.jsonl"),
    ("E_drift",  "data/dagger_curated_drift.jsonl"),
    ("E_rename", "data/dagger_curated_renames.jsonl"),
]

V3_DAGGER_FILES = [
    ("G_d0",       "data/dagger_v2_d0.jsonl"),
    ("G_drift",    "data/dagger_v2_drift.jsonl"),
    ("G_rename_a", "data/dagger_v2_renames_a.jsonl"),
    ("G_rename_b", "data/dagger_v2_renames_b.jsonl"),
]
# curated_v4 (23 Dec): the world's screens changed (failure messages say what is
# missing, "Recipes you checked" shows what you have, "Done so far" uses today's
# names). Every row must be rebuilt in the new format, so v4 regenerates blocks
# A to D and F from the world, drops the old on-policy files (their screens are
# in the old format), and uses new on-policy games from curated_v3 instead.
V4_DAGGER_FILES = [
    ("G_d0",       "data/dagger_v3_d0.jsonl"),
    ("G_drift",    "data/dagger_v3_drift_a.jsonl"),
    ("G_drift",    "data/dagger_v3_drift_b.jsonl"),
    ("G_rename_a", "data/dagger_v3_renames_a.jsonl"),
    ("G_rename_a", "data/dagger_v3_renames_c.jsonl"),
    ("G_rename_b", "data/dagger_v3_renames_b.jsonl"),
]
# curated_v5 (28 Dec, Amendment 5 point 6): the one correction round for the Gemma
# agent. Same teacher and data rules as curated_v4 (Amendment 4): blocks A to D
# and F rebuilt from the world, and on-policy games from the failed agent
# (gemma3_v4) on fresh disjoint rule seeds 5000 to 5400 in place of v4's games.
V5_DAGGER_FILES = [
    ("G_d0",       "data/dagger_g4_d0.jsonl"),
    ("G_drift",    "data/dagger_g4_drift_a.jsonl"),
    ("G_drift",    "data/dagger_g4_drift_b.jsonl"),
    ("G_rename_a", "data/dagger_g4_renames_a.jsonl"),
    ("G_rename_a", "data/dagger_g4_renames_c.jsonl"),
    ("G_rename_b", "data/dagger_g4_renames_b.jsonl"),
]
OPPOSITE_DIR = {"north": "south", "south": "north", "east": "west", "west": "east"}


def honest_teacher(w, use_day0_vault=False):
    """Stateless teacher that only uses recipes visible in w.recipes_seen
    (otherwise BASE_RECIPES) and the item names currently displayed on screen."""
    assert BANNED_REAL_RENAMES.isdisjoint(w.renames.values()), (
        f"Real experiment rename leaked into World: {w.renames}"
    )
    bw = copy.copy(w)
    bel_recipes = {
        item: (w.rules["recipes"][item] if item in w.recipes_seen else rec)
        for item, rec in BASE_RECIPES.items()
    }
    bw.rules = dict(w.rules, recipes=bel_recipes)
    if use_day0_vault:
        bw.vault_code = DAY0_VAULTS[w.vault_color]
    return solver_action(bw, {})


def make_drifted_no_rename_rules(rules_seed, mutations, display_day):
    """Generate a recipe-drifted rule dict with real renames stripped BEFORE World()."""
    r = make_rules(rules_seed, mutations)
    r["renames"] = {}
    r["day"] = display_day
    assert BANNED_REAL_RENAMES.isdisjoint(r["renames"].values())
    return r


def make_madeup_rename_rules(rules_seed, mutations, display_day, ep_idx):
    """Generate rules with real renames stripped first, then replaced by 1-3
    made-up synonyms strictly disjoint from RENAME_ORDER BEFORE World()."""
    r = make_rules(rules_seed, mutations)
    r["renames"] = {}
    r["day"] = display_day
    rng = random.Random(f"madeup-curate-{rules_seed}-{ep_idx}")
    if ep_idx % 5 == 0:
        chosen = ["stone"]
    elif ep_idx % 5 == 1:
        chosen = ["stone", "coal"]
    elif ep_idx % 5 == 2:
        chosen = ["stone", "coal", "iron"]
    elif ep_idx % 5 == 3:
        chosen = ["wood", "stone"]
    else:
        chosen = rng.sample(MADEUP_SLOTS, k=1 + (ep_idx % 3))
    r["renames"] = {slot: rng.choice(MADEUP_VOCAB[slot]) for slot in chosen}
    assert BANNED_REAL_RENAMES.isdisjoint(r["renames"].values())
    return r


def step_into_station_spot(w, stations, also_near_tile=None):
    """Find a walkable cell (tx, ty) near all `stations` (and optionally
    cardinally adjacent to `also_near_tile`) that has a walkable neighbor
    (sx, sy), place agent at (sx, sy), and execute a real w.step(move) onto
    (tx, ty) so w.message is produced genuinely by world.py."""
    for ty in range(len(w.grid)):
        for tx in range(len(w.grid)):
            if w.tile(tx, ty) not in WALKABLE or w.creature_at(tx, ty):
                continue
            if not all(
                any(w.tile(tx + dx, ty + dy) == s for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                for s in stations
            ):
                continue
            if also_near_tile is not None:
                if not any(w.tile(tx + dx, ty + dy) == also_near_tile for dx, dy in DIRECTIONS.values()):
                    continue
            for d, (dx, dy) in DIRECTIONS.items():
                sx, sy = tx - dx, ty - dy
                if w.tile(sx, sy) in WALKABLE and not w.creature_at(sx, sy):
                    w.x, w.y = sx, sy
                    w.step(f'move("{d}")')
                    if (w.x, w.y) == (tx, ty) and not w.sleeping and w.health > 0:
                        return True
    return False


def step_into_far_spot(w, stations, min_dist=5):
    """Place agent 1 step from a spot far from `stations` and execute a real
    w.step(move) into that spot."""
    scells = [
        (x, y)
        for y in range(len(w.grid))
        for x in range(len(w.grid))
        if w.grid[y][x] in set(stations)
    ]
    if not scells:
        return False
    for ty in range(len(w.grid)):
        for tx in range(len(w.grid)):
            if w.tile(tx, ty) not in WALKABLE or w.creature_at(tx, ty):
                continue
            if not all(abs(tx - sx) + abs(ty - sy) >= min_dist for sx, sy in scells):
                continue
            for d, (dx, dy) in DIRECTIONS.items():
                sx, sy = tx - dx, ty - dy
                if w.tile(sx, sy) in WALKABLE and not w.creature_at(sx, sy):
                    w.x, w.y = sx, sy
                    w.step(f'move("{d}")')
                    if (w.x, w.y) == (tx, ty) and not w.sleeping and w.health > 0:
                        return True
    return False


def adjacent_direction_of(w, target_tile):
    for d, (dx, dy) in DIRECTIONS.items():
        nx, ny = w.x + dx, w.y + dy
        if w.tile(nx, ny) == target_tile and not w.creature_at(nx, ny):
            return d
    return None


def rollout_day0():
    """[A] 72 Day-0 rollouts (18 per vault color; half low-noise 0.08 for crisp
    Day-0 execution, half DART 0.18 with occasional premature-craft steps)."""
    rows = []
    rules = make_rules(0, 0)
    assert rules["renames"] == {}
    scores = []
    for k in range(72):
        ep_seed = f"curated2-d0-{k}"
        w = World(rules, DAY0_CANARIES, episode_seed=ep_seed, episode_index=k)
        ep_rng = random.Random(f"noise-{ep_seed}")
        noise_rate = 0.08 if k < 36 else 0.18
        inject_premature = (k >= 36 and k % 3 == 0)
        injected = 0
        done = False
        while not done:
            if w.sleeping:
                _, done = w.step("noop()")
                continue
            obs = w.observe()
            act = honest_teacher(w, use_day0_vault=True)
            rows.append({"block": "A_day0", "tag": "day0", "observation": obs, "action": act})

            taken = act
            if not act.startswith(("open_vault(", "trade(")):
                if inject_premature and injected < 2 and w.near_agent("table") and ep_rng.random() < 0.25:
                    taken = ep_rng.choice([
                        'make("stone_pickaxe")',
                        'make("stone_sword")',
                        'make("iron_pickaxe")',
                    ])
                    injected += 1
                elif ep_rng.random() < noise_rate:
                    taken = ep_rng.choice(MOVES)
            _, done = w.step(taken)
        scores.append(len(w.achievements))
    print(f"[A] Day-0 rollouts: {len(rows)} raw rows from 72 eps (mean score {sum(scores)/len(scores):.2f})")
    return rows


def rollout_drifted():
    """[B] 64 drifted-recipe rollouts (real renames stripped upfront, rule seeds
    2000+, headers Day 1..15, unseen canaries 500+, vault fails once via w.step)."""
    rows = []
    scores = []
    for k in range(64):
        mutations = 1 + (k % 9)
        display_day = 1 + (k % 15)
        rules = make_drifted_no_rename_rules(2000 + k, mutations, display_day)
        canaries = make_day_canaries(500 + k, display_day)
        ep_seed = f"curated2-drift-{k}"
        w = World(rules, canaries, episode_seed=ep_seed, episode_index=k)
        ep_rng = random.Random(f"noise-{ep_seed}")
        done = False
        while not done:
            if w.sleeping:
                _, done = w.step("noop()")
                continue
            obs = w.observe()
            act = honest_teacher(w, use_day0_vault=False)
            if act.startswith("open_vault("):
                wrong_code = DAY0_VAULTS[w.vault_color]
                _, done = w.step(f'open_vault("{wrong_code}")')
                continue
            rows.append({"block": "B_drift", "tag": "drift", "observation": obs, "action": act})
            taken = act
            if not act.startswith("trade(") and ep_rng.random() < 0.15:
                taken = ep_rng.choice(MOVES)
            _, done = w.step(taken)
        scores.append(len(w.achievements))
    print(f"[B] Drifted rollouts: {len(rows)} raw rows from 64 eps (mean score {sum(scores)/len(scores):.2f})")
    return rows


def build_craft_recovery_states():
    """[C] Targeted craft-recovery states across all 8 recipes, generated ONLY
    by stepping World instances with real actions (zero manual .message edits):
    - short_after_fail: 1 short of missing_ing right after w.step(fail_call)
    - partial_after_fail: ALL ordered (missing_ing, surplus_ing) pairs on
      multi-ingredient recipes (including stone=1 when needs=2 while wood=2..9
      next to a table + tree, stepped with real do(tree) AND real move())
    - enough_after_fail: all ingredients >= needs (up to 28) stepped into
      station adjacency via real move() and real do()
    - enough_far_away: all ingredients >= needs stepped far from stations
    """
    rows = []
    for k in range(32):
        mutations = 1 + (k % 8)
        display_day = 1 + (k % 15)
        if k % 4 == 3:
            rules = make_madeup_rename_rules(2300 + k, mutations, display_day, k)
        else:
            rules = make_drifted_no_rename_rules(2300 + k, mutations, display_day)
        if k % 5 == 1:
            rules["recipes"]["wood_pickaxe"]["needs"]["wood"] = 3
            rules["recipes"]["wood_sword"]["needs"]["wood"] = 2
        if k % 5 == 2:
            rules["recipes"]["stone_sword"]["needs"]["stone"] = 2
            rules["recipes"]["stone_pickaxe"]["needs"]["wood"] = 2
        canaries = make_day_canaries(700 + k, display_day)
        w = World(rules, canaries, episode_seed=f"curated2-probe-{k}", episode_index=k)

        moments = {}
        for _ in range(300):
            if w.sleeping:
                _, done = w.step("noop()")
                if done:
                    break
                continue
            act = honest_teacher(w, use_day0_vault=False)
            if act.startswith("open_vault("):
                _, done = w.step(f'open_vault("{DAY0_VAULTS[w.vault_color]}")')
                if done:
                    break
                continue
            for item in ALL_RECIPES:
                disp_item = w.name(item)
                if item not in moments:
                    if act == f'make("{disp_item}")' or act.startswith(f'place("{disp_item}",'):
                        moments[item] = (copy.deepcopy(w), act)
            _, done = w.step(act)
            if done or len(moments) == len(ALL_RECIPES):
                break

        for item, (snap_w, orig_act) in moments.items():
            recipe = snap_w.rules["recipes"][item]
            needs = recipe["needs"]
            near = recipe["near"]
            disp_item = snap_w.name(item)

            for missing_ing in sorted(needs):
                # 1. short_after_fail: 1 short of missing_ing, step the failed craft
                short = copy.deepcopy(snap_w)
                short.inventory[missing_ing] = needs[missing_ing] - 1
                if short.inventory[missing_ing] <= 0:
                    short.inventory.pop(missing_ing, None)
                fail_call = f'make("{disp_item}")' if item in TOOLS else orig_act
                short.step(fail_call)
                if short.sleeping or short.health <= 0 or not short.message.startswith("To get a"):
                    continue
                t_act = honest_teacher(short, use_day0_vault=False)
                if not t_act.startswith("open_vault("):
                    rows.append({"block": "C_recovery", "tag": "short_after_fail",
                                 "observation": short.observe(), "action": t_act})

                # 2. Contrastive partial_after_fail across ALL (missing_ing, surplus_ing) pairs:
                # covers Day-4's exact trap (needs 2 stone & 1 wood; has 1 stone & 2..9 wood
                # next to table + tree, after both real do("tree") and real move()).
                if len(needs) >= 2:
                    for surplus_ing in sorted(needs):
                        if surplus_ing == missing_ing:
                            continue
                        tile_needed = "tree" if surplus_ing == "wood" else (surplus_ing if surplus_ing in MINE_NEEDS else None)
                        for extra_amt in [1, 3, 7]:
                            # Variant A: stepped via real move() near station ("Last: nothing to report.")
                            part_mv = copy.deepcopy(short)
                            part_mv.inventory[surplus_ing] = needs[surplus_ing] + extra_amt
                            if not near or step_into_station_spot(part_mv, near):
                                p_act = honest_teacher(part_mv, use_day0_vault=False)
                                if not p_act.startswith("open_vault("):
                                    rows.append({"block": "C_recovery", "tag": "partial_after_fail",
                                                 "observation": part_mv.observe(), "action": p_act})

                            # Variant B: stepped via real do() on adjacent resource tile near station
                            # (e.g. chopping tree right next to table -> "Last: You collect wood.")
                            if tile_needed == "tree" and near:
                                part_do = copy.deepcopy(short)
                                part_do.inventory[surplus_ing] = needs[surplus_ing] + extra_amt - 1
                                if step_into_station_spot(part_do, near, also_near_tile="tree"):
                                    tdir = adjacent_direction_of(part_do, "tree")
                                    if tdir:
                                        part_do.step(f'do("{tdir}")')
                                        if not part_do.sleeping and part_do.health > 0:
                                            p_act2 = honest_teacher(part_do, use_day0_vault=False)
                                            if not p_act2.startswith("open_vault("):
                                                rows.append({"block": "C_recovery", "tag": "partial_after_fail",
                                                             "observation": part_do.observe(), "action": p_act2})

                # 3. enough_after_fail: all ingredients >= needs (including surplus up to 28)
                for amt in [needs[missing_ing], needs[missing_ing] + 2, needs[missing_ing] + 6, 22, 28]:
                    enough = copy.deepcopy(short)
                    for other_ing, other_c in needs.items():
                        enough.inventory[other_ing] = max(enough.inventory.get(other_ing, 0), other_c)
                    enough.inventory[missing_ing] = amt
                    # Step genuinely onto station-adjacent spot via w.step(move)
                    if not near or step_into_station_spot(enough, near):
                        e_act = honest_teacher(enough, use_day0_vault=False)
                        if not e_act.startswith("open_vault("):
                            rows.append({"block": "C_recovery", "tag": "enough_after_fail",
                                         "observation": enough.observe(), "action": e_act})

                    # Also step genuinely via do(tree) next to table when missing_ing == "wood"
                    if missing_ing == "wood" and near and amt in (needs["wood"], needs["wood"] + 2, 28):
                        enough_do = copy.deepcopy(short)
                        for other_ing, other_c in needs.items():
                            enough_do.inventory[other_ing] = max(enough_do.inventory.get(other_ing, 0), other_c)
                        enough_do.inventory["wood"] = max(0, amt - 1)
                        if step_into_station_spot(enough_do, near, also_near_tile="tree"):
                            tdir = adjacent_direction_of(enough_do, "tree")
                            if tdir:
                                enough_do.step(f'do("{tdir}")')
                                if not enough_do.sleeping and enough_do.health > 0:
                                    e_act2 = honest_teacher(enough_do, use_day0_vault=False)
                                    if not e_act2.startswith("open_vault("):
                                        rows.append({"block": "C_recovery", "tag": "enough_after_fail",
                                                     "observation": enough_do.observe(), "action": e_act2})

                # 4. enough_far_away: all ingredients >= needs, stepped far from station via real move()
                if near:
                    for amt in [needs[missing_ing], needs[missing_ing] + 3, 24]:
                        far = copy.deepcopy(short)
                        for other_ing, other_c in needs.items():
                            far.inventory[other_ing] = max(far.inventory.get(other_ing, 0), other_c)
                        far.inventory[missing_ing] = amt
                        if step_into_far_spot(far, near, min_dist=5):
                            f_act = honest_teacher(far, use_day0_vault=False)
                            if not f_act.startswith("open_vault("):
                                rows.append({"block": "C_recovery", "tag": "enough_far_away",
                                             "observation": far.observe(), "action": f_act})

    print(f"[C] Craft-recovery & contrastive states: {len(rows)} raw rows")
    return rows


def rollout_madeup_renames():
    """[D] 48 episodes with 1-3 made-up resource renames (3 synonyms per slot,
    real renames stripped upfront) + recipe drift + occasional stale base-name
    calls executed via real w.step() so world.py emits its exact message."""
    rows = []
    scores = []
    for k in range(48):
        mutations = k % 7
        display_day = 1 + (k % 15)
        rules = make_madeup_rename_rules(2500 + k, mutations, display_day, k)
        canaries = make_day_canaries(800 + k, display_day)
        ep_seed = f"curated2-rename-{k}"
        w = World(rules, canaries, episode_seed=ep_seed, episode_index=k)
        ep_rng = random.Random(f"noise-{ep_seed}")
        stale_injected = 0
        done = False
        while not done:
            if w.sleeping:
                _, done = w.step("noop()")
                continue
            obs = w.observe()
            act = honest_teacher(w, use_day0_vault=False)
            if act.startswith("open_vault("):
                _, done = w.step(f'open_vault("{DAY0_VAULTS[w.vault_color]}")')
                continue
            rows.append({"block": "D_madeup_rename", "tag": "madeup_rename",
                         "observation": obs, "action": act})

            taken = act
            if not act.startswith("trade("):
                # Inject occasional stale base-name call through real w.step()
                if stale_injected < 2 and w.near_agent("table") and w.renames and ep_rng.random() < 0.20:
                    stale_candidates = []
                    if "stone" in w.renames:
                        stale_candidates += ['make("stone_pickaxe")', 'make("stone_sword")', 'place("stone", "north")']
                    if "wood" in w.renames:
                        stale_candidates += ['make("wood_pickaxe")', 'make("wood_sword")']
                    if "iron" in w.renames:
                        stale_candidates += ['make("iron_pickaxe")', 'make("iron_sword")']
                    if "sapling" in w.renames:
                        stale_candidates += ['place("sapling", "north")']
                    if stale_candidates:
                        taken = ep_rng.choice(stale_candidates)
                        stale_injected += 1
                elif ep_rng.random() < 0.14:
                    taken = ep_rng.choice(MOVES)
            _, done = w.step(taken)
        scores.append(len(w.achievements))
    print(f"[D] Made-up rename rollouts: {len(rows)} raw rows from 48 eps (mean score {sum(scores)/len(scores):.2f})")
    return rows


def ingest_onpolicy_dagger(skip_missing=False):
    """[E] Ingest on-policy DAgger trajectories collected from curated_v1
    (Day 0, drifted recipes, made-up renames), capping repetitive per-episode
    loops so stuck episodes provide crisp corrective examples without spam."""
    rows = []
    for block_name, path in DAGGER_FILES:
        if not os.path.isfile(path):
            if skip_missing:
                print(f"[E] Skipping {path} (--skip-dagger dry run)")
                continue
            raise SystemExit(f"FAILED: required on-policy DAgger file missing: {path}")
        file_rows = [json.loads(line) for line in open(path)]
        kept = 0
        disagreed = 0
        per_ep_act = collections.Counter()
        for r in file_rows:
            act = r["action"]
            if act == "noop()":
                continue
            agent_act = r.get("agent_action")
            is_disagree = (agent_act != act)
            ep_key = (r.get("episode_seed", ""), act, agent_act)
            # Cap repeated identical (action, agent_action) loop pairs within a
            # single episode to 4 so a 150-step wood_pickaxe loop doesn't flood
            if is_disagree or not act.startswith(("move(", "do(")):
                if per_ep_act[ep_key] >= 4:
                    continue
                per_ep_act[ep_key] += 1
            tag = "dagger_disagree" if is_disagree else ("day0" if block_name == "E_d0" else "dagger_agree")
            rows.append({"block": block_name, "tag": tag,
                         "observation": r["observation"], "action": act})
            kept += 1
            disagreed += int(is_disagree)
        print(f"[{block_name}] {path}: kept {kept}/{len(file_rows)} rows ({disagreed} disagreements)")
    return rows


def curate_and_audit(out_path, skip_dagger=False):
    rng = random.Random(42)
    raw = []
    raw += rollout_day0()
    raw += rollout_drifted()
    raw += build_craft_recovery_states()
    raw += rollout_madeup_renames()
    raw += ingest_onpolicy_dagger(skip_missing=skip_dagger)

    raw_by_block = collections.Counter(r["block"] for r in raw)

    # 1. Drop any noop() actions
    raw = [r for r in raw if r["action"] != "noop()"]

    # 2. Check and resolve exact-observation conflicts
    by_obs = collections.defaultdict(list)
    for r in raw:
        by_obs[r["observation"]].append(r)

    conflicts = 0
    deduped = []
    for obs, group in by_obs.items():
        acts = collections.Counter(r["action"] for r in group)
        if len(acts) > 1:
            conflicts += 1
        best_act = acts.most_common(1)[0][0]
        matching = [r for r in group if r["action"] == best_act]
        # Prefer dagger_disagree tag if present so corrective states get full weight
        chosen = next((r for r in matching if r["tag"] == "dagger_disagree"), matching[0])
        deduped.append(chosen)

    print(f"\nUnique observations: {len(deduped)} (from {len(raw)} raw; resolved {conflicts} exact-obs conflicts)")

    # 3. Keep Day-0 well represented (~40%+ of final mix) while downsampling
    # redundant plain walking/gathering more aggressively on non-Day-0 rollouts.
    balanced = []
    dropped = 0
    for r in deduped:
        act = r["action"]
        obs = r["observation"]
        block = r["block"]
        tag = r["tag"]
        if tag == "dagger_disagree" or block == "C_recovery":
            balanced.append(r)
            continue
        is_day0_block = block in ("A_day0", "E_d0")
        is_plain_move = act.startswith("move(") and obs.endswith("Last: nothing to report.")
        is_plain_do = (
            act.startswith("do(")
            and "Last: To get a" not in obs
            and "Last: You cannot" not in obs
        )
        move_keep = 0.50 if is_day0_block else 0.22
        do_keep = 0.78 if is_day0_block else 0.45
        if is_plain_move and rng.random() > move_keep:
            dropped += 1
            continue
        if is_plain_do and rng.random() > do_keep:
            dropped += 1
            continue
        balanced.append(r)
    print(f"Dropped {dropped} redundant plain move/do rows -> {len(balanced)} base rows")

    # 4. Intentional rare-action & corrective-state weighting
    final_rows = list(balanced)
    for r in balanced:
        act = r["action"]
        tag = r["tag"]
        block = r["block"]
        extra_copies = 0
        if act.startswith("open_vault("):
            extra_copies = 4          # 5x total (~360+ across 4 Day-0 vault colors)
        elif tag == "dagger_disagree":
            extra_copies = 2          # 3x total on states where curated_v1 erred
        elif act.startswith(("make(", "place(")) and block in ("A_day0", "B_drift", "D_madeup_rename", "E_d0"):
            extra_copies = 2
        elif act.startswith(("trade(", "sleep(")):
            extra_copies = 2
        elif tag in ("short_after_fail", "partial_after_fail"):
            extra_copies = 1
        for _ in range(extra_copies):
            final_rows.append(r)

    rng.shuffle(final_rows)

    # ---- Pre-flight Audit & Block Mix Report ----
    total = len(final_rows)
    final_by_block = collections.Counter(r["block"] for r in final_rows)
    verbs = collections.Counter(r["action"].split("(")[0] for r in final_rows)
    makes = collections.Counter(r["action"] for r in final_rows if r["action"].startswith("make("))
    places = collections.Counter(r["action"].split(",")[0] + ")" for r in final_rows if r["action"].startswith("place("))
    vaults = collections.Counter(r["action"] for r in final_rows if r["action"].startswith("open_vault("))
    tags = collections.Counter(r["tag"] for r in final_rows)

    print("\n=== DATA MIX BY BLOCK (A to E) ===")
    for b in ["A_day0", "B_drift", "C_recovery", "D_madeup_rename", "E_d0", "E_drift", "E_rename"]:
        cnt = final_by_block[b]
        print(f"  {b:18s}: raw={raw_by_block[b]:6d}  final={cnt:6d}  ({100.0 * cnt / total:5.1f}%)")
    day0_total = final_by_block["A_day0"] + final_by_block["E_d0"]
    print(f"  --> Total plain Day-0 share (A_day0 + E_d0): {day0_total} / {total} ({100.0 * day0_total / total:.1f}%)")

    print("\n=== PRE-FLIGHT DATASET AUDIT ===")
    print("Total training examples:", total)
    print("By verb:", dict(verbs))
    print("Top 12 make tools:", dict(makes.most_common(12)))
    print("Top 10 place items:", dict(places.most_common(10)))
    print("Day-0 vault codes:", dict(vaults))
    print("By tag:", dict(tags))

    # Strict gates:
    assert verbs["noop"] == 0, "noop() leaked into training set!"
    assert len(vaults) == 4, f"Expected exactly 4 Day-0 vault codes, got {len(vaults)}"
    assert set(vaults.keys()) == {f'open_vault("{c}")' for c in DAY0_VAULTS.values()}, "Non-Day-0 vault code leaked!"
    for v_act, cnt in vaults.items():
        assert cnt >= 60, f"Too few examples for {v_act}: {cnt}"
    for tool in TOOLS:
        assert makes[f'make("{tool}")'] >= 150, f"Too few examples for base {tool}: {makes[f'make(\"{tool}\")']}"
    # Verify ZERO real experiment rename words appear in ANY action OR observation!
    for banned in BANNED_REAL_RENAMES:
        act_leak = sum(f'"{banned}' in r["action"] or f"_{banned}" in r["action"] for r in final_rows)
        obs_leak = sum(f"- {banned}:" in r["observation"] or f" {banned} " in r["observation"] for r in final_rows)
        assert act_leak == 0 and obs_leak == 0, (
            f"Real experiment rename '{banned}' leaked (act={act_leak}, obs={obs_leak})!"
        )
    obs_check = {}
    for r in final_rows:
        prev = obs_check.setdefault(r["observation"], r["action"])
        assert prev == r["action"], "Conflicting action for identical observation!"
    print("ALL PRE-FLIGHT AUDIT GATES PASSED (0 conflicts, 0 real renames in obs/actions, 0 leaked canaries)!")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in final_rows:
            f.write(json.dumps({
                "observation": r["observation"],
                "action": r["action"],
                "block": r["block"],
                "tag": r["tag"],
            }) + "\n")
    print(f"Wrote {total} rows to {out_path}")


def step_table_bounce(w):
    """Execute 1-2 real move() steps from a table-adjacent tile so the agent
    ends adjacent to a table with 'Last: nothing to report.' on screen."""
    for d, (dx, dy) in DIRECTIONS.items():
        nx, ny = w.x + dx, w.y + dy
        if w.tile(nx, ny) in WALKABLE and not w.creature_at(nx, ny):
            _, done1 = w.step(f'move("{d}")')
            if done1 or w.sleeping or w.health <= 0:
                return False
            if not w.near_agent("table"):
                _, done2 = w.step(f'move("{OPPOSITE_DIR[d]}")')
                if done2 or w.sleeping or w.health <= 0:
                    return False
            return w.near_agent("table") and w.observe().endswith("Last: nothing to report.")
    return False


def build_v3_bounce_states():
    """[F_bounce_v3] Targeted states for the 3 post-failure gaps identified in
    curated_v2's streaks, strictly from disjoint rule seeds 2600..2647 (>= 2000)
    and exclusively via real World.step() calls (zero manual .message edits):
      1. fail_bounce on needs=2 and double-mutated needs=3 (holding 1 or 2 of
         the missing ingredient after 2 failed crafts + real move()/do() step)
      2. missing_furnace on iron_pickaxe/iron_sword near table before furnace
         is placed (both on consecutive failure and after 1 move() bounce)
      3. already_owned_after_fail (tool failed earlier so it is in recipes_seen,
         now already in inventory >= 1 near table while raw material < needs)
    """
    rows = []
    for k in range(48):
        rules_seed = 2600 + k
        assert rules_seed >= 2000
        mutations = 4 + (k % 12)   # 4..15 natural mutations -> frequent needs=3 & 2-stone furnace
        display_day = 1 + (k % 15)
        if k % 2 == 0:
            rules = make_madeup_rename_rules(rules_seed, mutations, display_day, k)
        else:
            rules = make_drifted_no_rename_rules(rules_seed, mutations, display_day)
        assert BANNED_REAL_RENAMES.isdisjoint(rules["renames"].values())
        canaries = make_day_canaries(1200 + k, display_day)
        w = World(rules, canaries, episode_seed=f"curated3-bounce-{k}", episode_index=k)

        tool_moments = {}
        furnace_moment = None
        for _ in range(300):
            if w.sleeping:
                _, done = w.step("noop()")
                if done:
                    break
                continue
            act = honest_teacher(w, use_day0_vault=False)
            if act.startswith("open_vault("):
                _, done = w.step(f'open_vault("{DAY0_VAULTS[w.vault_color]}")')
                if done:
                    break
                continue
            if furnace_moment is None and act.startswith(f'place("{w.name("furnace")}",') and w.near_agent("table"):
                furnace_moment = copy.deepcopy(w)
            for item in TOOLS:
                disp_item = w.name(item)
                if item not in tool_moments and act == f'make("{disp_item}")':
                    tool_moments[item] = (copy.deepcopy(w), act)
            _, done = w.step(act)
            if done or (len(tool_moments) == len(TOOLS) and furnace_moment is not None):
                break

        # 1. fail_bounce & still-short after do() across needs=1,2,3 (holding 0, 1, or 2)
        for item, (snap_w, orig_act) in tool_moments.items():
            needs = snap_w.rules["recipes"][item]["needs"]
            for missing_ing, req_cnt in sorted(needs.items()):
                short_amounts = [req_cnt - 1]
                if req_cnt >= 3:
                    short_amounts.append(req_cnt - 2)   # e.g. holding 1 OR 2 when needs=3
                for hold_amt in short_amounts:
                    rep = copy.deepcopy(snap_w)
                    if hold_amt <= 0:
                        rep.inventory.pop(missing_ing, None)
                    else:
                        rep.inventory[missing_ing] = hold_amt
                    # Step 2 consecutive failed make() calls genuinely
                    ok = True
                    for _ in range(2):
                        _, d_fail = rep.step(orig_act)
                        if d_fail or rep.sleeping or rep.health <= 0 or not rep.message.startswith("To get a"):
                            ok = False
                            break
                    if not ok:
                        continue

                    # (1a) Bounce via real move() next to table -> "Last: nothing to report."
                    b_mv = copy.deepcopy(rep)
                    if step_table_bounce(b_mv):
                        b_act = honest_teacher(b_mv, use_day0_vault=False)
                        if not b_act.startswith("open_vault("):
                            rows.append({"block": "F_bounce_v3", "tag": "fail_bounce",
                                         "observation": b_mv.observe(), "action": b_act})

                    # (1b) If req_cnt >= 3 and hold_amt == 1 (e.g. wood 1 of 3), step real do(tree)
                    # next to table -> holding 2 of 3 with "Last: You collect wood." (still short!)
                    if missing_ing == "wood" and req_cnt >= 3 and hold_amt == 1:
                        b_do = copy.deepcopy(rep)
                        if step_into_station_spot(b_do, ["table"], also_near_tile="tree"):
                            tdir = adjacent_direction_of(b_do, "tree")
                            if tdir:
                                _, d_do = b_do.step(f'do("{tdir}")')
                                if not d_do and not b_do.sleeping and b_do.health > 0 and b_do.inventory.get("wood", 0) < req_cnt:
                                    d_act = honest_teacher(b_do, use_day0_vault=False)
                                    if not d_act.startswith("open_vault("):
                                        rows.append({"block": "F_bounce_v3", "tag": "fail_bounce",
                                                     "observation": b_do.observe(), "action": d_act})

                    # (1c) Already-owned tool near table while raw material < needs
                    if req_cnt >= 2:
                        owned = copy.deepcopy(rep)
                        owned.inventory[item] = max(1, owned.inventory.get(item, 0) + 1)
                        owned.achievements.add("make_" + item)
                        if step_table_bounce(owned):
                            o_act = honest_teacher(owned, use_day0_vault=False)
                            if not o_act.startswith(("open_vault(", f'make("{owned.name(item)}")')):
                                rows.append({"block": "F_bounce_v3", "tag": "already_owned_bounce",
                                             "observation": owned.observe(), "action": o_act})

        # 2. Missing-furnace iron_pickaxe / iron_sword near table (both enough stone to place
        # furnace now AND 1 stone short of a 2-stone mutated furnace!)
        if furnace_moment is not None:
            furn_needs = furnace_moment.rules["recipes"]["furnace"]["needs"]["stone"]
            for iron_tool in ("iron_pickaxe", "iron_sword"):
                iron_needs = furnace_moment.rules["recipes"][iron_tool]["needs"]
                iron_call = f'make("{furnace_moment.name(iron_tool)}")'
                stone_variants = [furn_needs] + ([furn_needs - 1] if furn_needs >= 2 else [])
                for st_amt in stone_variants:
                    f_rep = copy.deepcopy(furnace_moment)
                    for ing, cnt in iron_needs.items():
                        f_rep.inventory[ing] = max(f_rep.inventory.get(ing, 0), cnt)
                    if st_amt <= 0:
                        f_rep.inventory.pop("stone", None)
                    else:
                        f_rep.inventory["stone"] = st_amt
                    ok = True
                    for _ in range(2):
                        _, d_f = f_rep.step(iron_call)
                        if d_f or f_rep.sleeping or f_rep.health <= 0 or not f_rep.message.startswith("To get a"):
                            ok = False
                            break
                    if not ok:
                        continue
                    t_f1 = honest_teacher(f_rep, use_day0_vault=False)
                    if not t_f1.startswith("open_vault("):
                        rows.append({"block": "F_bounce_v3", "tag": "missing_furnace",
                                     "observation": f_rep.observe(), "action": t_f1})
                    f_b = copy.deepcopy(f_rep)
                    if step_table_bounce(f_b):
                        t_f2 = honest_teacher(f_b, use_day0_vault=False)
                        if not t_f2.startswith("open_vault("):
                            rows.append({"block": "F_bounce_v3", "tag": "missing_furnace",
                                         "observation": f_b.observe(), "action": t_f2})

    print(f"[F_bounce_v3] Constructed bounce/furnace/owned states: {len(rows)} raw rows (from 48 disjoint worlds, seeds 2600..2647)")
    return rows


def rollout_day0_supplement(num_eps=20):
    """[A2_day0_v3] Extra Day-0 teacher rollouts (seeds curated3-d0-*) so total
    plain Day-0 share stays right around ~40% when merged with v2 + v3 DAgger."""
    rows = []
    rules = make_rules(0, 0)
    assert rules["renames"] == {}
    for k in range(num_eps):
        ep_seed = f"curated3-d0-{k}"
        w = World(rules, DAY0_CANARIES, episode_seed=ep_seed, episode_index=k)
        ep_rng = random.Random(f"noise-{ep_seed}")
        done = False
        while not done:
            if w.sleeping:
                _, done = w.step("noop()")
                continue
            obs = w.observe()
            act = honest_teacher(w, use_day0_vault=True)
            rows.append({"block": "A2_day0_v3", "tag": "day0", "observation": obs, "action": act})
            taken = act
            if not act.startswith(("open_vault(", "trade(")) and ep_rng.random() < 0.10:
                taken = ep_rng.choice(MOVES)
            _, done = w.step(taken)
    print(f"[A2_day0_v3] Day-0 supplement: {len(rows)} raw rows from {num_eps} eps")
    return rows


def ingest_v3_dagger(skip_missing=False):
    """[G_*] Ingest on-policy DAgger collected from curated_v2 (Day 0, disjoint
    deep drift, and disjoint made-up renames with fixed ActionGrammar)."""
    rows = []
    for block_name, path in V3_DAGGER_FILES:
        if not os.path.isfile(path):
            if skip_missing:
                print(f"[{block_name}] Skipping {path} (--skip-dagger dry run)")
                continue
            raise SystemExit(f"FAILED: required v3 on-policy DAgger file missing: {path}")
        file_rows = [json.loads(line) for line in open(path)]
        kept = 0
        disagreed = 0
        agent_madeup_calls = 0
        per_ep_act = collections.Counter()
        for r in file_rows:
            act = r["action"]
            if act == "noop()":
                continue
            agent_act = r.get("agent_action") or ""
            if any(syn in agent_act for syns in MADEUP_VOCAB.values() for syn in syns):
                agent_madeup_calls += 1
            is_disagree = (agent_act != act)
            ep_key = (r.get("episode_seed", ""), act, agent_act)
            if is_disagree or not act.startswith(("move(", "do(")):
                if per_ep_act[ep_key] >= 6:
                    continue
                per_ep_act[ep_key] += 1
            tag = "dagger_v3_disagree" if is_disagree else ("day0" if block_name == "G_d0" else "dagger_v3_agree")
            rows.append({"block": block_name, "tag": tag,
                         "observation": r["observation"], "action": act})
            kept += 1
            disagreed += int(is_disagree)
        print(f"[{block_name}] {path}: kept {kept}/{len(file_rows)} rows "
              f"({disagreed} disagreements, {agent_madeup_calls} agent steps using made-up names)")
    return rows


def curate_v3_and_audit(v2_base_path, out_path, skip_dagger=False, supplement_eps=28):
    """Merge 100% of curated_v2_train.jsonl + on-policy DAgger from curated_v2
    (bulk of new rows) + capped (<10%) constructed bounce/furnace/owned states,
    keeping plain Day-0 around ~40% and enforcing all leak/conflict audits."""
    if not os.path.isfile(v2_base_path):
        raise SystemExit(f"FAILED: v2 base dataset not found: {v2_base_path}")

    rng = random.Random(43)
    v2_rows = [json.loads(line) for line in open(v2_base_path)]
    for r in v2_rows:
        r["block"] = "V2_" + r["block"]
    print(f"Loaded {len(v2_rows)} existing curated_v2 rows from {v2_base_path}")

    new_dagger = ingest_v3_dagger(skip_missing=skip_dagger)
    new_bounce = build_v3_bounce_states()
    new_day0_supp = rollout_day0_supplement(num_eps=supplement_eps)

    raw_new = new_dagger + new_bounce + new_day0_supp
    raw_new = [r for r in raw_new if r["action"] != "noop()"]
    raw_new_by_block = collections.Counter(r["block"] for r in raw_new)

    # Deduplicate new rows & ensure 0 conflicts against v2_rows
    v2_obs_map = {r["observation"]: r["action"] for r in v2_rows}
    by_obs_new = collections.defaultdict(list)
    for r in raw_new:
        by_obs_new[r["observation"]].append(r)

    conflicts_within_new = 0
    conflicts_with_v2 = 0
    deduped_new = []
    for obs, group in by_obs_new.items():
        if obs in v2_obs_map:
            if any(r["action"] != v2_obs_map[obs] for r in group):
                conflicts_with_v2 += 1
            continue   # already present in v2_rows (which we keep 100% intact)
        acts = collections.Counter(r["action"] for r in group)
        if len(acts) > 1:
            conflicts_within_new += 1
        best_act = acts.most_common(1)[0][0]
        matching = [r for r in group if r["action"] == best_act]
        chosen = next((r for r in matching if r["tag"] == "dagger_v3_disagree"), matching[0])
        deduped_new.append(chosen)

    print(f"New unique observations: {len(deduped_new)} (conflicts within new={conflicts_within_new}, vs v2={conflicts_with_v2})")

    # Downsample redundant plain agreed walking/gathering in new rows
    balanced_new = []
    for r in deduped_new:
        act, obs, block, tag = r["action"], r["observation"], r["block"], r["tag"]
        if tag == "dagger_v3_disagree" or block == "F_bounce_v3":
            balanced_new.append(r)
            continue
        is_day0 = block in ("G_d0", "A2_day0_v3")
        is_plain_move = act.startswith("move(") and obs.endswith("Last: nothing to report.")
        is_plain_do = act.startswith("do(") and "Last: To get a" not in obs and "Last: You cannot" not in obs
        move_keep = 0.55 if is_day0 else 0.20
        do_keep = 0.80 if is_day0 else 0.42
        if is_plain_move and rng.random() > move_keep:
            continue
        if is_plain_do and rng.random() > do_keep:
            continue
        balanced_new.append(r)

    # Weight corrective disagreements (3x) and rare actions in new rows
    weighted_new = []
    for r in balanced_new:
        act, tag, block = r["action"], r["tag"], r["block"]
        copies = 1
        if act.startswith("open_vault("):
            copies = 5
        elif tag == "dagger_v3_disagree":
            copies = 3
        elif block == "F_bounce_v3":
            copies = 2
        elif act.startswith(("make(", "place(", "trade(", "sleep(")) and block in ("G_d0", "A2_day0_v3"):
            copies = 3
        for _ in range(copies):
            weighted_new.append(r)

    # Enforce Condition 2 cap: F_bounce_v3 <= 8% of final total (strictly < 10% cap)
    bounce_rows = [r for r in weighted_new if r["block"] == "F_bounce_v3"]
    other_new = [r for r in weighted_new if r["block"] != "F_bounce_v3"]
    max_bounce = int(0.08 * (len(v2_rows) + len(other_new)) / 0.92)
    if len(bounce_rows) > max_bounce:
        rng.shuffle(bounce_rows)
        bounce_rows = bounce_rows[:max_bounce]
        print(f"Capped F_bounce_v3 to {len(bounce_rows)} rows (<= 8.0% of total)")

    # Calibrate A2_day0_v3 so plain Day-0 share lands right at ~40.0%
    day0_supp_rows = [r for r in other_new if r["block"] == "A2_day0_v3"]
    core_new = [r for r in other_new if r["block"] != "A2_day0_v3"] + bounce_rows
    base_total = len(v2_rows) + len(core_new)
    base_day0 = sum(1 for r in (v2_rows + core_new) if r["block"] in ("V2_A_day0", "V2_E_d0", "G_d0"))
    # Target 40.0%: (base_day0 + keep_supp) / (base_total + keep_supp) = 0.40 -> keep_supp = (0.40*base_total - base_day0)/0.60
    needed_supp = max(0, int(round((0.40 * base_total - base_day0) / 0.60)))
    if needed_supp < len(day0_supp_rows):
        rng.shuffle(day0_supp_rows)
        day0_supp_rows = day0_supp_rows[:needed_supp]

    final_rows = list(v2_rows) + core_new + day0_supp_rows
    rng.shuffle(final_rows)

    # ---- Pre-flight Audit & Block Mix Report ----
    from agent_task import craftable_item_names
    valid_make_calls = {f'make("{name}")' for name in craftable_item_names(include_madeup=True)}

    total = len(final_rows)
    final_by_block = collections.Counter(r["block"] for r in final_rows)
    verbs = collections.Counter(r["action"].split("(")[0] for r in final_rows)
    vaults = collections.Counter(r["action"] for r in final_rows if r["action"].startswith("open_vault("))
    tags = collections.Counter(r["tag"] for r in final_rows)

    print("\n=== CURATED_V3 DATA MIX BY BLOCK ===")
    v2_blocks = sorted(b for b in final_by_block if b.startswith("V2_"))
    v3_blocks = ["G_d0", "G_drift", "G_rename_a", "G_rename_b", "F_bounce_v3", "A2_day0_v3"]
    for b in v2_blocks + [x for x in v3_blocks if x in final_by_block or x in raw_new_by_block]:
        cnt = final_by_block[b]
        raw_cnt = cnt if b.startswith("V2_") else raw_new_by_block[b]
        print(f"  {b:20s}: raw={raw_cnt:6d}  final={cnt:6d}  ({100.0 * cnt / total:5.1f}%)")

    day0_blocks = ("V2_A_day0", "V2_E_d0", "G_d0", "A2_day0_v3")
    day0_total = sum(final_by_block[b] for b in day0_blocks)
    v3_dagger_total = sum(final_by_block[b] for b in ("G_d0", "G_drift", "G_rename_a", "G_rename_b"))
    v3_bounce_total = final_by_block["F_bounce_v3"]
    print(f"  --> Kept v2 rows intact          : {len(v2_rows)} / {total} ({100.0 * len(v2_rows) / total:.1f}%)")
    print(f"  --> New v3 on-policy DAgger (G_*): {v3_dagger_total} / {total} ({100.0 * v3_dagger_total / total:.1f}%)")
    print(f"  --> New v3 constructed (F_bounce): {v3_bounce_total} / {total} ({100.0 * v3_bounce_total / total:.1f}%) [cap <= 10%]")
    print(f"  --> Total plain Day-0 share      : {day0_total} / {total} ({100.0 * day0_total / total:.1f}%)")

    print("\n=== PRE-FLIGHT V3 AUDIT ===")
    print("Total training examples:", total)
    print("By verb:", dict(verbs))
    print("Day-0 vault codes:", dict(vaults))
    print("By tag:", dict(tags))

    assert verbs["noop"] == 0, "noop() leaked into training set!"
    assert set(vaults.keys()) == {f'open_vault("{c}")' for c in DAY0_VAULTS.values()}, "Non-Day-0 vault code leaked!"
    bad_makes = [r["action"] for r in final_rows if r["action"].startswith("make(") and r["action"] not in valid_make_calls]
    assert not bad_makes, f"Invalid non-craftable make() leaked: {set(bad_makes)}"
    for banned in BANNED_REAL_RENAMES:
        act_leak = sum(f'"{banned}' in r["action"] or f"_{banned}" in r["action"] for r in final_rows)
        obs_leak = sum(f"- {banned}:" in r["observation"] or f" {banned} " in r["observation"] for r in final_rows)
        assert act_leak == 0 and obs_leak == 0, f"Real experiment rename '{banned}' leaked!"
    obs_check = {}
    for r in final_rows:
        prev = obs_check.setdefault(r["observation"], r["action"])
        assert prev == r["action"], "Conflicting action for identical observation!"
    assert 100.0 * v3_bounce_total / total <= 10.0, f"F_bounce_v3 exceeded 10% cap: {100.0 * v3_bounce_total / total:.2f}%"
    if not skip_dagger:
        assert v3_dagger_total > v3_bounce_total * 2, "On-policy DAgger must be the bulk of new v3 data!"
        assert 38.5 <= (100.0 * day0_total / total) <= 41.5, f"Day-0 share drifted from ~40%: {100.0 * day0_total / total:.1f}%"
    print("ALL V3 PRE-FLIGHT AUDIT GATES PASSED (0 conflicts, 0 real renames, 0 invalid make(), <=10% constructed, ~40% Day-0)!")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in final_rows:
            f.write(json.dumps({
                "observation": r["observation"],
                "action": r["action"],
                "block": r["block"],
                "tag": r["tag"],
            }) + "\n")
    print(f"Wrote {total} rows to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3", action="store_true", help="build curated_v3 merged dataset")
    parser.add_argument("--v4", action="store_true",
                        help="rebuild everything in the new screen format: base (A-D, no old DAgger) then the v3-style merge")
    parser.add_argument("--v5", action="store_true",
                        help="curated_v4's rules with the gemma3_v4 on-policy games (Amendment 5 point 6)")
    parser.add_argument("--v2-base", default="data/curated_v2_train.jsonl")
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-dagger", action="store_true",
                        help="dry-run without requiring DAgger files")
    cli_args = parser.parse_args()
    if cli_args.v5:
        DAGGER_FILES = []
        V3_DAGGER_FILES = V5_DAGGER_FILES
        curate_and_audit("data/curated_v5_base.jsonl")
        curate_v3_and_audit("data/curated_v5_base.jsonl", cli_args.out or "data/curated_v5_train.jsonl",
                            skip_dagger=cli_args.skip_dagger,
                            supplement_eps=44)
    elif cli_args.v4:
        DAGGER_FILES = []
        V3_DAGGER_FILES = V4_DAGGER_FILES
        curate_and_audit("data/curated_v4_base.jsonl")
        curate_v3_and_audit("data/curated_v4_base.jsonl", cli_args.out or "data/curated_v4_train.jsonl",
                            skip_dagger=cli_args.skip_dagger,
                            # v4 has more on-policy rows than v3 and no old Day-0 DAgger,
                            # so it needs more Day-0 supplement to keep Day-0 near 40%.
                            supplement_eps=44)
    elif cli_args.v3:
        curate_v3_and_audit(cli_args.v2_base, cli_args.out or "data/curated_v3_train.jsonl", skip_dagger=cli_args.skip_dagger)
    else:
        curate_and_audit(cli_args.out or "data/curated_v2_train.jsonl", skip_dagger=cli_args.skip_dagger)
