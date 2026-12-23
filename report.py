# Summary of a day-0 agent's tests, with a pass/fail verdict, readable without Claude.
#
#   python report.py hint_dagger6
#
# Reads runs/<name>/eval_day*.json, play_log_day*.jsonl and probes.json, and prints
# them next to the earlier agents. Copy the whole output into any AI (or read it)
# to judge the agent; the pass rules are printed at the end.

import json
import os
import sys

from world import BASE_RECIPES, TOOLS, display_name, make_rules

name = sys.argv[1] if len(sys.argv) > 1 else "hint_dagger6"
agents = [a for a in ["curated_v2", "curated_v3"] if a != name] + [name]
days = [0, 2, 4, 5, 10]


def game_results(agent, day):
    path = f"runs/{agent}/eval_day{day}.json"
    suffix = ""
    if not os.path.exists(path):
        # hint_dagger3's day-2 test was saved with a suffix.
        path = f"runs/{agent}/eval_day{day}_recipesline.json"
        suffix = "_recipesline"
    if not os.path.exists(path):
        return None
    e = json.load(open(path))
    crafts = 0
    crafts_by_game = {}
    places_by_game = {}
    log_path = f"runs/{agent}/play_log_day{day}{suffix}.jsonl"
    if os.path.exists(log_path):
        for line in open(log_path):
            row = json.loads(line)
            if row["action"].startswith("make("):
                crafts += 1
                crafts_by_game[row["episode"]] = crafts_by_game.get(row["episode"], 0) + 1
            if row["action"].startswith("place("):
                places_by_game[row["episode"]] = places_by_game.get(row["episode"], 0) + 1
    return {
        "score": e["achievements_per_episode"],
        "worst": min(e["achievements_each_episode"]),
        "vaults": e["vaults_opened"],
        "vault_tries": e.get("vault_tries"),
        "pickaxe": e["achievement_rates"].get("make_stone_pickaxe"),
        "crafts": crafts,
        "max_crafts_one_game": max(crafts_by_game.values()) if crafts_by_game else 0,
        "max_places_one_game": max(places_by_game.values()) if places_by_game else 0,
        "deaths": e["deaths"],
        "episodes": e["episodes"],
        "rates": e["achievement_rates"],
    }


print(f"=== Game tests (16 games per day; score out of 22) ===")
print(f"{'agent':14s} {'day':>3s} {'score':>6s} {'worst':>5s} {'vaults':>6s} {'tries':>5s} {'pickaxe':>7s} {'crafts':>6s} {'max/game':>8s} {'deaths':>6s}")
for agent in agents:
    for day in days:
        r = game_results(agent, day)
        if r is None:
            continue
        pickaxe = f"{r['pickaxe']:.0%}" if r["pickaxe"] is not None else "-"
        print(f"{agent:14s} {day:3d} {r['score']:6.2f} {r['worst']:5d} {r['vaults']:6d} {str(r['vault_tries']):>5s} "
              f"{pickaxe:>7s} {r['crafts']:6d} {r['max_crafts_one_game']:8d} {r['deaths']:6d}")
    print()

print("=== Probes (share of situations where the agent made the right kind of move) ===")
kinds = ["short_after_fail", "enough_after_fail", "enough_far_away", "vault_failed",
         "day0", "renamed", "fail_repeat", "fail_bounce"]
print(f"{'agent':14s} " + " ".join(f"{k[:14]:>14s}" for k in kinds))
for agent in agents:
    path = f"runs/{agent}/probes.json"
    if not os.path.exists(path):
        continue
    results = json.load(open(path))["results"]
    print(f"{agent:14s} " + " ".join(f"{results[k]['right_kind_of_move']:14.0%}" if k in results else f"{'-':>14s}" for k in kinds))

# ---- Verdict for the named agent ----
# The gate agreed on 21 Dec: day 0 strong, every probe passes, and no game stuck
# in a crafting loop on any tested day. Scores on later days are shown above but
# not gated: a frozen agent dropped cold onto day 4 or 10 meets several rule
# changes at once, which the real run (one change a day, training every night)
# never does.
print(f"\n=== Verdict for {name} ===")
checks = []
d0 = game_results(name, 0)
if d0:
    checks.append(("day 0 score >= 19.5 (16 games; about 0.5 is noise)", d0["score"] >= 19.5, f"{d0['score']:.2f}"))
    checks.append(("day 0 opens all 16 vaults", d0["vaults"] == 16, str(d0["vaults"])))
for day in days:
    r = game_results(name, day)
    if r:
        checks.append((f"day {day}: no crafting loop (at most 30 crafts in any one game; a normal game needs about 6-9)",
                       r["max_crafts_one_game"] <= 30, str(r["max_crafts_one_game"])))
        # Added 23 Dec, before curated_v4 was trained: placing a stone and mining it
        # back over and over is a loop too. A normal game places about 3-5 things.
        checks.append((f"day {day}: no placing loop (at most 30 place() calls in any one game)",
                       r["max_places_one_game"] <= 30, str(r["max_places_one_game"])))
d5 = game_results(name, 5)
if d5:
    r5 = make_rules(0, 5)
    for base_item, rec in sorted(r5["recipes"].items()):
        if rec != BASE_RECIPES[base_item]:
            ach_key = f"make_{base_item}" if base_item in TOOLS else f"place_{base_item}"
            disp = display_name(base_item, r5["renames"])
            succ_games = round(d5["rates"].get(ach_key, 0.0) * d5["episodes"])
            checks.append((f"day 5 changed recipe {disp} succeeds in >= 4/{d5['episodes']} games",
                           succ_games >= 4, f"{succ_games}/{d5['episodes']}"))
path = f"runs/{name}/probes.json"
if os.path.exists(path):
    results = json.load(open(path))["results"]
    bars = {"short_after_fail": 0.95, "enough_after_fail": 0.95, "enough_far_away": 0.90,
            "vault_failed": 1.0, "day0": 0.90, "renamed": 0.72,
            "fail_repeat": 0.95, "fail_bounce": 0.95}
    for kind, bar in bars.items():
        if kind in results:
            value = results[kind]["right_kind_of_move"]
            checks.append((f"probe {kind} >= {bar:.0%}", value >= bar, f"{value:.0%}"))
        else:
            checks.append((f"probe {kind} >= {bar:.0%}", False, "missing"))
for text, ok, value in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}: {value}")
missing = [d for d in days if game_results(name, d) is None]
if missing or not os.path.exists(path):
    print(f"  (not finished yet: days {missing}{', probes' if not os.path.exists(path) else ''})")
elif all(ok for _, ok, _ in checks):
    print("  ALL PASS: ready for the 5-day pilot.")
else:
    print("  NOT READY: see the FAIL lines. Do not start the pod run.")
