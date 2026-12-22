"""
Play the text world yourself in the terminal.

    python play.py              # day 0
    python play.py 12           # day 12 (recipes changed, stone is "rock")
    python play.py 12 3         # day 12, episode 3

Type actions exactly as the agent would, for example:
    move("north")   do("east")   place("table", "south")   make("wood_pickaxe")
    sleep()   noop()   trade("ABC123")   open_vault("ABC123")

Shortcuts: w a s d to move, then i j k l to do() north/west/south/east.
Type "rules" to see today's recipes, "q" to quit.
"""

import sys

from world import ACHIEVEMENTS, World, make_day_canaries, make_rules

RUN_SEED = 0
day = int(sys.argv[1]) if len(sys.argv) > 1 else 0
episode = int(sys.argv[2]) if len(sys.argv) > 2 else 0

SHORTCUTS = {
    "w": 'move("north")', "a": 'move("west")', "s": 'move("south")', "d": 'move("east")',
    "i": 'do("north")', "j": 'do("west")', "k": 'do("south")', "l": 'do("east")',
}

rules = make_rules(RUN_SEED, day)
canaries = make_day_canaries(RUN_SEED, day)
world = World(rules, canaries, episode_seed=f"{RUN_SEED}-{day}-{episode}", episode_index=episode)

print(world.observe())
done = False
while not done:
    text = input("\n> ").strip()
    if text == "q":
        break
    if text == "rules":
        for name, r in rules["recipes"].items():
            needs = ", ".join(f"{c} {world.name(i)}" for i, c in r["needs"].items())
            near = " near " + " and ".join(r["near"]) if r["near"] else ""
            print(f"  {world.name(name)}: {needs}{near}")
        continue
    action = SHORTCUTS.get(text, text)
    obs, done = world.step(action)
    print()
    print(obs)

print()
print(f"Achievements: {len(world.achievements)} / {len(ACHIEVEMENTS)}")
for a in sorted(world.achievements):
    print("  " + a)
