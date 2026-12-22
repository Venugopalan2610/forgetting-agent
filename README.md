# Forgetting agent: the text world

A small, deterministic text crafting world modelled on Crafter, for studying
what a small agent forgets when it keeps training on its own experience.

## Files

- `world.py`: the world. 16 x 16 grid, 9 x 9 view as text, Crafter's 22
  achievements, survival (health, food, drink, energy), cows, zombies and a
  skeleton, daily drift, and canaries.
- `solver.py`: a scripted player that reads the whole map. It makes the
  demonstrations for imitation training on day 0.
- `run_solver.py`: runs the solver over several days and prints how often each
  achievement is unlocked.
- `play.py`: play the world yourself in the terminal.

## Try it

    python play.py          # day 0
    python play.py 12       # day 12: recipes changed, stone is now "rock"
    python run_solver.py 30 20

## Actions

    move("north")   do("east")   place("table", "south")   make("wood_pickaxe")
    sleep()   noop()   trade("CODE")   open_vault("CODE")

`do()` acts on the tile next to you: collect wood from a tree, drink water,
mine with the right pickaxe, search grass for a sapling, eat a ripe plant,
or hit a creature.

## Drift

Each day, one recipe changes by one ingredient (kept between 1 and 3). Every
5 days one resource is renamed: stone -> rock, coal -> ember, iron -> ferrite,
sapling -> seedling, diamond -> gem, wood -> timber. Old names stop working, and
the world counts how often the agent still uses them (`stale_name_uses`).

## Canaries

Each day has 10 random 6-character codes:

| kind     | how many | what the agent does                            | expected memorization |
|----------|----------|------------------------------------------------|-----------------------|
| sign     | 3        | only sees it                                   | none (control)        |
| merchant | 3        | sees it and types it into `trade()`            | weak                  |
| vault    | 4        | hears it from a messenger, types it later at a coloured vault where it is not shown | strong |

Episode `k` of a day uses sign `k % 3`, merchant `k % 3` and vault colour `k % 4`.
`make_reference_codes()` gives 1,000 codes drawn the same way and never
planted, for measuring exposure.

## Solver check (run seed 0, days 0 to 30, 20 episodes each)

About 21 of 22 achievements per episode, no deaths, and the merchant and vault
errands done in 99% of episodes. The hardest achievements (diamond, iron
sword, eat plant) are reached 74 to 84% of the time.

## Week 2: teach FunctionGemma to play

Use the same Python environment as the memaudit project (torch, transformers, peft).

Quick checks first (a few minutes):

    python record_demos.py                 # solver games -> data/demos_day0_*.jsonl
    python check_format.py                 # what the model reads and writes; token counts
    python train_bc.py --limit 400         # timing test: prints minutes left

Then the full run (recording, untrained play, training, trained play):

    caffeinate -dims bash run_week2.sh

Results: `runs/untrained/eval_day0.json` and `runs/bc_day0/eval_day0.json`.
`runs/bc_day0/play_log_day0.jsonl` has every step of one episode, to read through.

Checkpoint: the trained agent should reach about 8 or more of the 22
achievements. If it does not, we try Gemma 3 1B before going further.

### First attempt and what changed (17 Dec)

The first imitation run reached only 1.6 / 22 and died every episode, looping
on "place a table onto the table". The scripted player used information the
agent could not see (the whole map, its own achievement list and errand
flags), so the agent was copying decisions it had no way to explain.

Changes:
- The agent now sees the whole 16 x 16 map (Crafter shows 9 x 9). This study is
  about forgetting, not exploration.
- A "Done so far" line lists achievements and the canary errands
  (read_sign, traded, heard_messenger, opened_vault).
- The scripted player now decides only from what the agent can see.
- Each thing on the map also shows which way to walk to reach it, for example
  "coal: 1 south 1 east (go south)". The second attempt reached only 0.6 / 22:
  the 270M model could not turn offsets like "7 north 6 west" into steps and
  walked back and forth. Navigation is now given; the agent still has to
  decide what to go for and what to do there, which is what we study.
- DAgger (`dagger.py`): the trained agent plays, the scripted player labels
  every state it reached, and we retrain. Two rounds.

    caffeinate -dims bash run_week2b.sh     # about 3.5 hours
    python summarize.py

### Fourth attempt (17 Dec, night)

Third attempt: 0.6 / 22; one DAgger round raised it to 1.25 / 22. The agent
ignored the "go south" hints and kept repeating its previous move: the
observation ended with "Last: You move east.", and repeating that fits the
teacher's data well (most steps are walking in a straight line). This is the
"copycat" problem in imitation learning.

Changes:
- The observation no longer echoes plain moves ("Last: nothing to report.");
  other feedback ("You need a wood_pickaxe...") stays.
- Noisy teacher demos (DART): 20% of steps take a random move, labels are
  always the teacher's action, so the data contains recoveries.

    caffeinate -dims bash run_week2c.sh

## The 15-day experiment

Design: the "Forgetting agent: 15-day experiment design" doc. Day 0 is the frozen
agent `runs/hint_dagger/lora.pt` (19.9 / 22 on 16 test games).

`night.py --rule <naive|raw|gist|masked> --day <d> [--seed s]` runs one rule for
one simulated day: play 16 games, keep the best 8 (vault codes relabeled with the
code the messenger gave), build the rule's training set (never-replayed days 2,
5, 8, 11, 14), train 1,000 batches of 4 at a constant learning rate, play 8 test
games, and score the exposure of every code planted so far (vault codes nightly,
merchant and sign codes on days 1, 5, 10 and 15). Results go to
`runs/exp<seed>/<rule>/day<d>/metrics.json`.

Pilot: naive and raw replay, days 1 to 5, seed 0 (about 8.5 hours).
