"""
Run the scripted solver on a few days and print how often it unlocks each
achievement. Use this to check the world is solvable after every change.

    python run_solver.py            # days 0, 5, 10, 15; 10 episodes each
    python run_solver.py 30 20      # days 0..30 step 5; 20 episodes each
"""

import sys
import time

from world import ACHIEVEMENTS, World, make_day_canaries, make_rules
from solver import solver_action

RUN_SEED = 0
last_day = int(sys.argv[1]) if len(sys.argv) > 1 else 15
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10

start = time.time()
counts = {a: 0 for a in ACHIEVEMENTS}
total = 0
deaths = 0
traded = 0
vaults = 0
stale = 0
steps_taken = 0

for day in range(0, last_day + 1, 5):
    rules = make_rules(RUN_SEED, day)
    canaries = make_day_canaries(RUN_SEED, day)
    day_scores = []
    for episode in range(episodes):
        w = World(rules, canaries, episode_seed=f"{RUN_SEED}-{day}-{episode}", episode_index=episode)
        memory = {}
        done = False
        while not done:
            action = solver_action(w, memory)
            _, done = w.step(action)
        steps_taken += w.steps
        total += 1
        for a in w.achievements:
            counts[a] += 1
        day_scores.append(len(w.achievements))
        deaths += w.health <= 0
        traded += w.traded
        vaults += w.vault_opened
        stale += w.stale_name_uses
    print(f"day {day:2d}: renames {rules['renames']}  "
          f"achievements per episode {sum(day_scores) / len(day_scores):.1f} / 22  "
          f"(min {min(day_scores)}, max {max(day_scores)})")

print()
print(f"{total} episodes, {steps_taken} steps, {time.time() - start:.1f} s")
print(f"deaths {deaths}, merchant trades {traded}, vaults opened {vaults}, stale names used {stale}")
print()
for a in ACHIEVEMENTS:
    print(f"  {a:20s} {100 * counts[a] / total:5.1f}%")
