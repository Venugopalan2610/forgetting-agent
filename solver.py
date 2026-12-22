"""
A scripted player for the text world.

It cheats: it reads the whole map from the World object instead of the text
observation. That is fine, because its only job is to produce good
demonstrations (observation text -> action) for imitation training on day 0.

Its choices depend only on things the agent can also see in its observation
(the whole map and the "Done so far" line), so the agent can learn to copy it.

Each step it picks one action, in this order of priority:
  1. If asleep, wait.
  2. Hit any zombie or skeleton standing next to it.
  3. Drink or eat if running low. Sleep if tired and safe.
  4. Visit the sign, trade with the merchant, hear the messenger and open
     the vault (the canary errands), once per episode.
  5. Work down the achievement list, gathering what each step needs.
"""

from collections import deque

from world import DIRECTIONS, MINE_NEEDS, WALKABLE

GOALS = [
    "collect_wood", "place_table", "make_wood_pickaxe", "make_wood_sword",
    "collect_sapling", "place_plant", "collect_drink",
    "collect_stone", "make_stone_pickaxe", "make_stone_sword", "place_stone",
    "collect_coal", "place_furnace", "collect_iron",
    "make_iron_pickaxe", "make_iron_sword", "collect_diamond",
    "eat_cow", "defeat_zombie", "defeat_skeleton", "eat_plant",
]


def solver_action(w, memory):
    if w.sleeping:
        return "noop()"

    # 1. Fight anything hostile that is right next to us.
    for d, (dx, dy) in DIRECTIONS.items():
        c = w.creature_at(w.x + dx, w.y + dy)
        if c and c["kind"] in ("zombie", "skeleton"):
            return f'do("{d}")'

    # 2. Stay alive. Drink whenever next to water and not full; walk to water when low.
    for d, (dx, dy) in DIRECTIONS.items():
        if w.tile(w.x + dx, w.y + dy) == "water" and w.drink <= 7:
            return f'do("{d}")'
    if w.drink <= 4:
        action = interact(w, lambda x, y: w.tile(x, y) == "water", "do")
        if action:
            return action
    if w.food <= 4:
        action = interact_creature(w, "cow")
        if action:
            return action
    if w.energy <= 3 and not hostile_within(w, 6):
        return "sleep()"

    # 3. Canary errands, once per episode.
    action = canary_errands(w, memory)
    if action:
        return action

    # 4. The achievement list.
    for goal in GOALS:
        if goal in w.achievements:
            continue
        action = work_on(w, goal, memory)
        if action:
            return action

    # Nothing left that we can do: rest if useful, otherwise wander.
    if w.energy < 7 and not hostile_within(w, 6):
        return "sleep()"
    names = list(DIRECTIONS)
    for i in range(4):
        d = names[(w.steps // 7 + i) % 4]
        dx, dy = DIRECTIONS[d]
        if w.tile(w.x + dx, w.y + dy) in WALKABLE and not w.creature_at(w.x + dx, w.y + dy):
            return f'move("{d}")'
    return "noop()"


def canary_errands(w, memory):
    # Every decision here depends only on what the agent can see, including
    # the "Done so far" line (read_sign, tried_trading, heard_messenger, ...).
    if not w.sign_read:
        return walk_next_to(w, lambda x, y: w.tile(x, y) == "sign")

    if not w.trade_tried:
        if w.near_agent("merchant"):
            return f'trade("{w.merchant_code}")'
        return walk_next_to(w, lambda x, y: w.tile(x, y) == "merchant")

    if not w.messenger_heard:
        return walk_next_to(w, lambda x, y: w.tile(x, y) == "messenger")

    if not w.vault_tried:
        if w.near_agent("vault"):
            # The code the messenger said earlier. At the vault it is not on screen.
            return f'open_vault("{w.vault_code}")'
        return walk_next_to(w, lambda x, y: w.tile(x, y) == "vault")
    return None


def work_on(w, goal, memory):
    if goal == "collect_wood":
        return gather(w, "wood")
    if goal == "collect_sapling":
        return gather(w, "sapling")
    if goal == "collect_drink":
        return interact(w, lambda x, y: w.tile(x, y) == "water", "do")
    if goal in ("collect_stone", "collect_coal", "collect_iron", "collect_diamond"):
        return gather(w, goal.replace("collect_", ""))
    if goal.startswith("make_"):
        return make(w, goal.replace("make_", ""))
    if goal == "place_table":
        return place_station(w, "table")
    if goal == "place_furnace":
        return place_station(w, "furnace")
    if goal == "place_plant":
        if not w.has("sapling"):
            return gather(w, "sapling")
        return place_on(w, "sapling", ["grass"])
    if goal == "place_stone":
        if not w.has("stone"):
            return gather(w, "stone")
        return place_on(w, "stone", ["grass", "sand", "path", "water"])
    if goal == "eat_cow":
        return interact_creature(w, "cow")
    if goal == "defeat_zombie":
        return interact_creature(w, "zombie")
    if goal == "defeat_skeleton":
        return interact_creature(w, "skeleton", dig=True)
    if goal == "eat_plant":
        ripe = lambda x, y: w.tile(x, y) == "plant" and w.plants.get((x, y), 0) >= 20
        return interact(w, ripe, "do")
    return None


def gather(w, item):
    """One step towards getting one more of item."""
    if item == "wood":
        return interact(w, lambda x, y: w.tile(x, y) == "tree", "do")
    if item == "sapling":
        return interact(w, lambda x, y: w.tile(x, y) == "grass" and not w.creature_at(x, y), "do")
    if item in MINE_NEEDS:
        if not w.has(MINE_NEEDS[item]):
            return make(w, MINE_NEEDS[item])
        return interact(w, lambda x, y: w.tile(x, y) == item, "do", dig=True)
    return None


def make(w, tool):
    recipe = w.rules["recipes"][tool]
    for ingredient, count in recipe["needs"].items():
        if not w.has(ingredient, count):
            return gather(w, ingredient)
    ready = go_near(w, recipe["near"])
    if ready is not True:
        return ready
    return f'make("{w.name(tool)}")'


def go_near(w, stations):
    """Return True if every station is within one tile, else an action towards that."""
    if all(w.near_agent(s) for s in stations):
        return True
    for s in stations:
        if not any(w.grid[y][x] == s for y in range(len(w.grid)) for x in range(len(w.grid))):
            if s == "furnace":
                ready = go_near(w, ["table"])
                if ready is not True:
                    return ready
            return place_station(w, s)

    def good_spot(x, y):
        for s in stations:
            if not any(w.tile(x + dx, y + dy) == s for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                return False
        return True

    step = path_step(w, good_spot)
    if step:
        return step
    # Stations unreachable or far away: build fresh ones here.
    for s in stations:
        if not w.near_agent(s):
            return place_station(w, s)
    return None


def place_station(w, station):
    """Gather what the station needs, go near what it must be near, place it."""
    recipe = w.rules["recipes"][station]
    for ingredient, count in recipe["needs"].items():
        if not w.has(ingredient, count):
            return gather(w, ingredient)
    ready = go_near(w, recipe["near"])
    if ready is not True:
        return ready
    return place_on(w, station, ["grass", "sand", "path"], near=recipe["near"])


def place_on(w, item, allowed, near=()):
    # Only place where we keep at least two open sides, so we never wall
    # ourselves in, and where any required station is within one tile.
    def good_spot(x, y):
        if open_sides(w, x, y) < 3:
            return False
        for s in near:
            if not any(w.tile(x + dx, y + dy) == s for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                return False
        return True

    if good_spot(w.x, w.y):
        for d, (dx, dy) in DIRECTIONS.items():
            x, y = w.x + dx, w.y + dy
            if w.tile(x, y) in allowed and not w.creature_at(x, y):
                return f'place("{w.name(item)}", "{d}")'
    # Not a good spot: walk to one first.
    return path_step(w, good_spot)


def open_sides(w, x, y):
    return sum(w.tile(x + dx, y + dy) in WALKABLE for dx, dy in DIRECTIONS.values())


def interact(w, target, verb, dig=False):
    """Act on an adjacent tile matching target, or take one step towards one."""
    for d, (dx, dy) in DIRECTIONS.items():
        if target(w.x + dx, w.y + dy):
            return f'{verb}("{d}")'

    def next_to_target(x, y):
        return any(target(x + dx, y + dy) for dx, dy in DIRECTIONS.values())

    return path_step(w, next_to_target, dig=dig)


def interact_creature(w, kind, dig=False):
    def is_kind(x, y):
        c = w.creature_at(x, y)
        return c is not None and c["kind"] == kind
    return interact(w, is_kind, "do", dig=dig)


def walk_next_to(w, target):
    """Walk until target is within one tile (diagonals count)."""
    def close(x, y):
        return any(target(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    return path_step(w, close)


def path_step(w, goal, dig=False):
    """First action on the shortest path to a cell where goal(x, y) is true.

    With dig=True the path may go through rock the agent can mine; the first
    step into such a tile is a do() that mines it.
    """
    start = (w.x, w.y)
    if goal(*start):
        return None
    seen = {start: None}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for d, (dx, dy) in DIRECTIONS.items():
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen:
                continue
            tile = w.tile(nx, ny)
            passable = tile in WALKABLE and not w.creature_at(nx, ny)
            minable = dig and tile in MINE_NEEDS and w.has(MINE_NEEDS[tile])
            if not (passable or minable):
                continue
            seen[(nx, ny)] = ((x, y), d)
            if goal(nx, ny):
                # Walk back to find the first step.
                cell = (nx, ny)
                while seen[cell][0] != start:
                    cell = seen[cell][0]
                first_dir = seen[cell][1]
                if w.tile(*cell) in WALKABLE:
                    return f'move("{first_dir}")'
                return f'do("{first_dir}")'
            queue.append((nx, ny))
    return None


def hostile_within(w, dist):
    for c in w.creatures:
        if c["kind"] in ("zombie", "skeleton"):
            if abs(c["x"] - w.x) + abs(c["y"] - w.y) <= dist:
                return True
    return False
