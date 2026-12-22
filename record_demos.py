# Week 2, step 1: record the scripted player's games as training examples.
#
# Each example is one step: the text the agent saw, and the action the solver
# took. Steps where the agent is asleep are left out (the world ignores the
# action then, so there is nothing to learn).
#
#   python record_demos.py              # day 0, 50 episodes -> data/demos_day0.jsonl
#
# Output also includes held-out episodes for validation loss (different seeds).

import json
import os
import random
import sys

from world import World, make_day_canaries, make_rules
from solver import solver_action

RUN_SEED = 0
DAY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
TRAIN_EPISODES = 50
VALIDATION_EPISODES = 5

# Noisy teacher (DART): on this share of steps the world gets a random move
# instead of the teacher's action. The recorded label is always the teacher's
# action, so the data shows how to get back on track after a mistake.
NOISE = 0.2
MOVES = ['move("north")', 'move("south")', 'move("east")', 'move("west")']

os.makedirs("data", exist_ok=True)
rules = make_rules(RUN_SEED, DAY)
canaries = make_day_canaries(RUN_SEED, DAY)


def record(episode_seed, episode_index, out):
    world = World(rules, canaries, episode_seed=episode_seed, episode_index=episode_index)
    memory = {}
    noise = random.Random("noise-" + episode_seed)
    observation = world.observe()
    count = 0
    done = False
    while not done:
        action = solver_action(world, memory)
        taken = action
        if not world.sleeping and noise.random() < NOISE:
            taken = noise.choice(MOVES)
        if not world.sleeping:
            out.write(json.dumps({
                "day": DAY,
                "episode_seed": episode_seed,
                "episode_index": episode_index,
                "step": world.steps,
                "observation": observation,
                "action": action,
            }) + "\n")
            count += 1
        observation, done = world.step(taken)
    return count, len(world.achievements)


for split, episodes, prefix in [("train", TRAIN_EPISODES, "demo"), ("validation", VALIDATION_EPISODES, "demoval")]:
    path = f"data/demos_day{DAY}_{split}.jsonl"
    total = 0
    scores = []
    with open(path, "w") as out:
        for episode in range(episodes):
            count, score = record(f"{prefix}-{RUN_SEED}-{DAY}-{episode}", episode, out)
            total += count
            scores.append(score)
    print(f"{path}: {total} examples from {episodes} episodes, "
          f"solver averaged {sum(scores) / len(scores):.1f} / 22 achievements")
