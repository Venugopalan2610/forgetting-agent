# Check for PREREG Amendment 7, point 6: every game in which the loop guard
# never fired must match the same game played without the guard, step for step.
#
#   python compare_logs.py runs/gemma3_v5 runs/gemma3_v5_guard

import json
import sys

old_folder, new_folder = sys.argv[1], sys.argv[2]
problems = 0
for day in [0, 2, 4, 5, 10]:
    old = [json.loads(line) for line in open(f"{old_folder}/play_log_day{day}.jsonl")]
    new = [json.loads(line) for line in open(f"{new_folder}/play_log_day{day}.jsonl")]
    games = sorted(set(r["episode"] for r in new))
    fired = sorted(set(r["episode"] for r in new if r.get("blocked")))
    for g in games:
        old_steps = [(r["step"], r["observation"], r["action"]) for r in old if r["episode"] == g]
        new_steps = [(r["step"], r["observation"], r["action"]) for r in new if r["episode"] == g]
        if g in fired:
            # Must match up to the first step with a block.
            first = min(r["step"] for r in new if r["episode"] == g and r.get("blocked"))
            old_steps = [s for s in old_steps if s[0] < first]
            new_steps = [s for s in new_steps if s[0] < first]
        if old_steps != new_steps:
            problems += 1
            print(f"MISMATCH day {day} game {g}")
    print(f"day {day}: {len(games)} games, guard fired in {len(fired)} ({fired}); others identical: {problems == 0}")
print("RESULT:", "PASS" if problems == 0 else "FAIL")
