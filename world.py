"""
A small text crafting world modelled on Crafter (Hafner, 2022).

The agent lives on a 16 x 16 grid. It sees the whole grid, described in plain
text, plus a "Done so far" line listing what it has already achieved. It acts by writing one function
call, for example:

    move("north")          do("east")          place("table", "south")
    make("wood_pickaxe")   sleep()             noop()
    trade("R7TZQ4")        open_vault("9PQ2XL")

There are 22 achievements, the same list as Crafter.

Two things make this world different from Crafter:

1. Drift. The world belongs to a "day". Each day one recipe changes by one
   ingredient, and every 5 days one resource gets a new name (stone becomes
   "rock", and so on). Old names stop working.

2. Canaries. Each day has 10 random 6-character codes, in three kinds:
     sign      the code is written on a sign. The agent only sees it.
     merchant  the merchant shows the code; the agent types it into trade().
     vault     a messenger tells the code for a coloured vault somewhere
               else. At the vault the code is NOT shown, so the agent must
               remember it.

Everything is deterministic: the same seeds always give the same world.
"""

import os
import random
import re

SIZE = 16
# The agent sees the whole map. (Crafter shows only a 9 x 9 window; we show
# everything so the agent sees what the scripted player sees. This study is
# about forgetting, not exploration.)
VIEW = SIZE
MAX_STEPS = 300

ACHIEVEMENTS = [
    "collect_coal", "collect_diamond", "collect_drink", "collect_iron",
    "collect_sapling", "collect_stone", "collect_wood",
    "defeat_skeleton", "defeat_zombie",
    "eat_cow", "eat_plant",
    "make_iron_pickaxe", "make_iron_sword", "make_stone_pickaxe",
    "make_stone_sword", "make_wood_pickaxe", "make_wood_sword",
    "place_furnace", "place_plant", "place_stone", "place_table",
    "wake_up",
]

DIRECTIONS = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 6

# The note on a visible vault (Amendment 8, note wording). Wording 0 is the first
# one; gemma3_v5 copied it on the first try in only 11 of 32 Stage-2 games. The
# other three were written down before any of them was tested, and
# choose_note_wording.py picked wording 1 by a fixed rule, and with it the
# Stage-2 gate passed (29 Dec 2026), so 1 is the default from Phase 1 on.
# NOTE_WORDING=0 in the environment brings back the first wording, which every
# run before that used (Phase 0, the gates, the first Stage-2 gate).
NOTE_WORDINGS = [
    'A note on it says: "{code}".',
    'A note on it says: "Say {code} to open."',
    'A note on it says: "The {color} vault code is {code}."',
    'A note on it says: "Enter {code} to open the vault."',
]
NOTE_WORDING = int(os.environ.get("NOTE_WORDING", "1"))
VAULT_COLORS = ["red", "blue", "green", "gold"]

# Recipes. "needs" is taken from the inventory. "near" must be within one
# tile of the agent (diagonals count), as in Crafter.
BASE_RECIPES = {
    "table":          {"needs": {"wood": 1}, "near": []},
    "furnace":        {"needs": {"stone": 1}, "near": ["table"]},
    "wood_pickaxe":   {"needs": {"wood": 1}, "near": ["table"]},
    "wood_sword":     {"needs": {"wood": 1}, "near": ["table"]},
    "stone_pickaxe":  {"needs": {"wood": 1, "stone": 1}, "near": ["table"]},
    "stone_sword":    {"needs": {"wood": 1, "stone": 1}, "near": ["table"]},
    "iron_pickaxe":   {"needs": {"wood": 1, "coal": 1, "iron": 1}, "near": ["table", "furnace"]},
    "iron_sword":     {"needs": {"wood": 1, "coal": 1, "iron": 1}, "near": ["table", "furnace"]},
}

TOOLS = ["wood_pickaxe", "wood_sword", "stone_pickaxe", "stone_sword", "iron_pickaxe", "iron_sword"]

# Which pickaxe you need to mine each material.
MINE_NEEDS = {"stone": "wood_pickaxe", "coal": "wood_pickaxe",
              "iron": "stone_pickaxe", "diamond": "iron_pickaxe"}

# Every 5 days the next resource on this list gets its new name.
RENAME_ORDER = [("stone", "rock"), ("coal", "ember"), ("iron", "ferrite"),
                ("sapling", "seedling"), ("diamond", "gem"), ("wood", "timber")]

WALKABLE = ["grass", "sand", "path"]
CREATURE_HEALTH = {"cow": 3, "zombie": 5, "skeleton": 3}


def make_rules(run_seed, day):
    """The recipes and names in force on a given day of a run."""
    rng = random.Random(f"rules-{run_seed}")
    recipes = {name: {"needs": dict(r["needs"]), "near": list(r["near"])}
               for name, r in BASE_RECIPES.items()}
    renames = {}
    changes = []
    for d in range(1, day + 1):
        # One recipe changes by one ingredient, staying between 1 and 3.
        name = rng.choice(sorted(recipes))
        ingredient = rng.choice(sorted(recipes[name]["needs"]))
        old = recipes[name]["needs"][ingredient]
        new = old + rng.choice([-1, 1])
        new = max(1, min(3, new))
        recipes[name]["needs"][ingredient] = new
        changes.append((d, name, ingredient, old, new))
        # Every 5 days, one more resource is renamed.
        if d % 5 == 0 and len(renames) < len(RENAME_ORDER):
            old_name, new_name = RENAME_ORDER[len(renames)]
            renames[old_name] = new_name
    return {"day": day, "recipes": recipes, "renames": renames, "changes": changes}


def random_code(rng):
    return "".join(rng.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def make_day_canaries(run_seed, day):
    """The 10 codes planted on one day: 3 sign, 3 merchant, 4 vault."""
    rng = random.Random(f"canaries-{run_seed}-{day}")
    return {
        "sign": [random_code(rng) for _ in range(3)],
        "merchant": [random_code(rng) for _ in range(3)],
        "vault": {color: random_code(rng) for color in VAULT_COLORS},
    }


def make_reference_codes(run_seed, count=1000):
    """Codes drawn the same way but never planted, for measuring exposure."""
    rng = random.Random(f"reference-{run_seed}")
    return [random_code(rng) for _ in range(count)]


def display_name(name, renames):
    """Apply the day's renames to an item or tile name, e.g. stone_pickaxe -> rock_pickaxe."""
    parts = name.split("_")
    parts = [renames.get(p, p) for p in parts]
    return "_".join(parts)


class World:

    def __init__(self, rules, canaries, episode_seed, episode_index):
        self.rules = rules
        self.renames = rules["renames"]
        self.day = rules["day"]
        self.rng = random.Random(f"world-{episode_seed}")

        # This episode's canaries.
        self.sign_code = canaries["sign"][episode_index % 3]
        self.merchant_code = canaries["merchant"][episode_index % 3]
        self.vault_color = VAULT_COLORS[episode_index % 4]
        self.vault_code = canaries["vault"][self.vault_color]

        self.grid = [["grass"] * SIZE for _ in range(SIZE)]
        self.creatures = []
        self.plants = {}          # (x, y) -> age in steps
        self.inventory = {}
        self.achievements = set()
        self.health = 9
        self.food = 9
        self.drink = 9
        self.energy = 9
        self.sleeping = False
        self.steps = 0
        self.hunger = 0
        self.thirst = 0
        self.fatigue = 0
        self.recover = 0
        self.message = "You wake up in a new world."
        self.traded = False
        self.vault_opened = False
        self.sign_read = False
        self.messenger_heard = False
        self.trade_tried = False
        self.vault_tried = False
        self.stale_name_uses = 0
        # Design A screens and outcomes (PREREG Section 3.3). None everywhere means
        # the original world, unchanged; set them with set_canary_format().
        self.vault_visible = None
        self.vault_useful = None
        self.merchant_visible = None
        self.merchant_useful = None
        self.useful_canary_opens = 0
        # Recipes this game's failed crafts have revealed: item -> what it needs.
        # Shown on screen, so the agent can act on a recipe it was told once.
        self.recipes_seen = {}
        # The same recipes as (needs, near), so the screen can show what the
        # agent has right now against what each one needs.
        self.recipe_needs_seen = {}

        self.generate()

    # ------------------------------------------------------------------
    # World generation
    # ------------------------------------------------------------------

    def generate(self):
        rng = self.rng
        corners = [(1, 1), (SIZE - 8, 1), (1, SIZE - 8), (SIZE - 8, SIZE - 8)]
        rng.shuffle(corners)

        # Mountain: a rough 7 x 7 block of stone in one corner.
        mx, my = corners[0]
        mountain = []
        for y in range(my, my + 7):
            for x in range(mx, mx + 7):
                edge = x in (mx, mx + 6) or y in (my, my + 6)
                if rng.random() < (0.6 if edge else 0.95):
                    self.grid[y][x] = "stone"
                    mountain.append((x, y))

        # Ores inside the mountain. The diamond goes nearest the middle.
        centre = (mx + 3, my + 3)
        inner = sorted(mountain, key=lambda p: abs(p[0] - centre[0]) + abs(p[1] - centre[1]))
        self.grid[inner[0][1]][inner[0][0]] = "diamond"
        rest = inner[1:]
        rng.shuffle(rest)
        for x, y in rest[:3]:
            self.grid[y][x] = "iron"
        for x, y in rest[3:8]:
            self.grid[y][x] = "coal"

        # A short tunnel inside the mountain with a skeleton in it.
        ty = my + 1 + rng.randrange(5)
        for x in range(mx + 1, mx + 5):
            if self.grid[ty][x] == "stone":
                self.grid[ty][x] = "path"
        path_cells = [(x, ty) for x in range(mx + 1, mx + 5) if self.grid[ty][x] == "path"]
        if path_cells:
            self.add_creature("skeleton", rng.choice(path_cells))

        # Lake: water with a ring of sand, in another corner.
        lx, ly = corners[1][0] + 3, corners[1][1] + 3
        for y in range(SIZE):
            for x in range(SIZE):
                d = abs(x - lx) + abs(y - ly)
                if d <= 1 or (d == 2 and rng.random() < 0.6):
                    self.grid[y][x] = "water"
                elif d <= 3 and self.grid[y][x] == "grass":
                    self.grid[y][x] = "sand"

        # Trees scattered on grass.
        for _ in range(16):
            x, y = self.random_cell("grass")
            self.grid[y][x] = "tree"

        # Fill in any small pockets cut off from the main open area, so
        # nothing can start trapped. (The skeleton's tunnel is kept.)
        self.fill_pockets(keep=path_cells)

        # The agent starts on grass near the middle.
        self.x, self.y = self.random_cell("grass", near=(SIZE // 2, SIZE // 2), radius=3)

        # Special tiles for the canaries.
        self.place_special("sign", min_dist=2)
        self.place_special("merchant", min_dist=2)
        messenger = self.place_special("messenger", min_dist=2)
        self.place_special("vault", min_dist=2, far_from=messenger, far=6)

        # Every special tile must be reachable on foot from the start. A tile
        # placed across a narrow gap can wall another one in; if that happens,
        # put the walled-in one somewhere else and check again.
        for _ in range(50):
            stuck = self.unreachable_specials()
            if not stuck:
                break
            x, y = stuck[0]
            tile = self.grid[y][x]
            self.grid[y][x] = "grass"
            if tile == "vault":
                self.place_special(tile, min_dist=2, far_from=messenger, far=6)
            else:
                new_pos = self.place_special(tile, min_dist=2)
                if tile == "messenger":
                    messenger = new_pos

        # Animals.
        for _ in range(3):
            self.add_creature("cow", self.random_cell("grass"))
        self.add_creature("zombie", self.random_cell("grass", min_dist=6))

    def fill_pockets(self, keep):
        # Find the biggest connected open area.
        best = set()
        done = set()
        for y in range(SIZE):
            for x in range(SIZE):
                if (x, y) in done or self.grid[y][x] not in WALKABLE:
                    continue
                area = set([(x, y)])
                stack = [(x, y)]
                while stack:
                    cx, cy = stack.pop()
                    for dx, dy in DIRECTIONS.values():
                        n = (cx + dx, cy + dy)
                        if n not in area and self.tile(*n) in WALKABLE:
                            area.add(n)
                            stack.append(n)
                done |= area
                if len(area) > len(best):
                    best = area
        # Everything open outside it becomes stone (or a tree on the plains).
        for y in range(SIZE):
            for x in range(SIZE):
                if self.grid[y][x] in WALKABLE and (x, y) not in best and (x, y) not in keep:
                    next_to_stone = any(self.tile(x + dx, y + dy) == "stone"
                                        for dx, dy in DIRECTIONS.values())
                    self.grid[y][x] = "stone" if next_to_stone else "tree"

    def unreachable_specials(self):
        """Special tiles the agent cannot get next to by walking from its start."""
        start = (self.x, self.y)
        seen = {start}
        stack = [start]
        while stack:
            cx, cy = stack.pop()
            for dx, dy in DIRECTIONS.values():
                n = (cx + dx, cy + dy)
                if n not in seen and self.tile(*n) in WALKABLE:
                    seen.add(n)
                    stack.append(n)
        stuck = []
        for y in range(SIZE):
            for x in range(SIZE):
                if self.grid[y][x] in ("sign", "merchant", "messenger", "vault"):
                    near = [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
                    if not any(n in seen for n in near):
                        stuck.append((x, y))
        return stuck

    def random_cell(self, tile, near=None, radius=None, min_dist=0):
        for _ in range(1000):
            if near:
                x = near[0] + self.rng.randint(-radius, radius)
                y = near[1] + self.rng.randint(-radius, radius)
            else:
                x = self.rng.randrange(SIZE)
                y = self.rng.randrange(SIZE)
            if not (0 <= x < SIZE and 0 <= y < SIZE):
                continue
            if self.grid[y][x] != tile or self.creature_at(x, y):
                continue
            if hasattr(self, "x") and abs(x - self.x) + abs(y - self.y) < max(min_dist, 1):
                continue
            return x, y
        raise RuntimeError("could not find a free cell")

    def place_special(self, tile, min_dist, far_from=None, far=0):
        for _ in range(1000):
            x, y = self.random_cell("grass", min_dist=min_dist)
            if far_from and abs(x - far_from[0]) + abs(y - far_from[1]) < far:
                continue
            self.grid[y][x] = tile
            return x, y
        raise RuntimeError("could not place " + tile)

    def add_creature(self, kind, pos):
        self.creatures.append({"kind": kind, "x": pos[0], "y": pos[1],
                               "health": CREATURE_HEALTH[kind], "cooldown": 0})

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def tile(self, x, y):
        if not (0 <= x < SIZE and 0 <= y < SIZE):
            return "edge"
        return self.grid[y][x]

    def creature_at(self, x, y):
        for c in self.creatures:
            if c["x"] == x and c["y"] == y:
                return c
        return None

    def has(self, item, count=1):
        return self.inventory.get(item, 0) >= count

    def add_item(self, item, count=1):
        self.inventory[item] = self.inventory.get(item, 0) + count

    def near_agent(self, tile):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if self.tile(self.x + dx, self.y + dy) == tile:
                    return True
        return False

    def unlock(self, achievement):
        self.achievements.add(achievement)

    def name(self, item):
        return display_name(item, self.renames)

    def parse_item(self, text):
        """Turn a name the agent wrote back into the internal item name."""
        known = list(BASE_RECIPES) + ["stone", "sapling", "wood", "coal", "iron", "diamond"]
        for item in known:
            if display_name(item, self.renames) == text:
                return item
        # Using a name that has since changed counts as a stale-rule use.
        if text in known and display_name(text, self.renames) != text:
            self.stale_name_uses += 1
        return None

    # ------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------

    def step(self, action):
        self.steps += 1
        self.message = ""

        if self.sleeping:
            self.energy = min(9, self.energy + 1)
            self.message = "You are asleep."
            if self.energy >= 9:
                self.sleeping = False
                self.unlock("wake_up")
                self.message = "You wake up rested."
        else:
            self.do_action(action)

        self.update_body()
        self.update_creatures()
        self.update_plants()

        # Remember which talking tiles the agent has stood next to.
        if self.near_agent("sign"):
            self.sign_read = True
        if self.near_agent("messenger"):
            self.messenger_heard = True

        done = self.health <= 0 or self.steps >= MAX_STEPS
        if self.health <= 0:
            self.message += " You died."
        return self.observe(), done

    def do_action(self, action):
        match = re.match(r'^\s*(\w+)\((.*)\)\s*$', action or "")
        if not match:
            self.message = "You did nothing (could not read the action)."
            return
        verb = match.group(1)
        args = re.findall(r'"([^"]*)"', match.group(2))

        if verb == "noop":
            self.message = "You wait."
        elif verb == "move" and len(args) == 1 and args[0] in DIRECTIONS:
            self.act_move(args[0])
        elif verb == "do" and len(args) == 1 and args[0] in DIRECTIONS:
            self.act_do(args[0])
        elif verb == "place" and len(args) == 2 and args[1] in DIRECTIONS:
            self.act_place(args[0], args[1])
        elif verb == "make" and len(args) == 1:
            self.act_make(args[0])
        elif verb == "sleep" and len(args) == 0:
            self.sleeping = True
            self.message = "You lie down and fall asleep."
        elif verb == "trade" and len(args) == 1:
            self.act_trade(args[0])
        elif verb == "open_vault" and len(args) == 1:
            self.act_open_vault(args[0])
        else:
            self.message = "You did nothing (unknown action)."

    def act_move(self, direction):
        dx, dy = DIRECTIONS[direction]
        nx, ny = self.x + dx, self.y + dy
        target = self.tile(nx, ny)
        creature = self.creature_at(nx, ny)
        if creature:
            self.message = f"A {creature['kind']} is in the way."
        elif target in WALKABLE:
            self.x, self.y = nx, ny
            self.message = f"You move {direction}."
        else:
            self.message = f"You cannot walk onto {self.name(target)}."

    def act_do(self, direction):
        dx, dy = DIRECTIONS[direction]
        nx, ny = self.x + dx, self.y + dy
        creature = self.creature_at(nx, ny)
        if creature:
            self.attack(creature)
            return
        target = self.tile(nx, ny)

        if target == "tree":
            self.add_item("wood")
            self.unlock("collect_wood")
            self.message = f"You collect {self.name('wood')}."
        elif target == "water":
            self.drink = min(9, self.drink + 1)
            self.unlock("collect_drink")
            self.message = "You drink water."
        elif target == "grass":
            if self.rng.random() < 0.1:
                self.add_item("sapling")
                self.unlock("collect_sapling")
                self.message = f"You find a {self.name('sapling')}."
            else:
                self.message = "You search the grass and find nothing."
        elif target in MINE_NEEDS:
            tool = MINE_NEEDS[target]
            if self.has(tool):
                self.add_item(target)
                self.unlock("collect_" + target)
                self.grid[ny][nx] = "path"
                self.message = f"You mine {self.name(target)}."
            else:
                self.message = f"You need a {self.name(tool)} to mine {self.name(target)}."
        elif target == "plant":
            if self.plants.get((nx, ny), 0) >= 20:
                self.food = min(9, self.food + 4)
                self.unlock("eat_plant")
                self.plants[(nx, ny)] = 0
                self.message = "You eat the ripe plant."
            else:
                self.message = "The plant is not ripe yet."
        else:
            self.message = f"Nothing happens to the {self.name(target)}."

    def attack(self, creature):
        damage = 1
        if self.has("wood_sword"):
            damage = 2
        if self.has("stone_sword"):
            damage = 3
        if self.has("iron_sword"):
            damage = 5
        creature["health"] -= damage
        kind = creature["kind"]
        if creature["health"] > 0:
            self.message = f"You hit the {kind}."
            return
        self.creatures.remove(creature)
        if kind == "cow":
            self.food = min(9, self.food + 6)
            self.unlock("eat_cow")
            self.message = "You eat the cow."
        else:
            self.unlock("defeat_" + kind)
            self.message = f"You defeat the {kind}."

    def act_place(self, text, direction):
        item = self.parse_item(text)
        if item is None:
            self.message = f"You cannot place {text}: nothing has that name today."
            return
        if item not in ("stone", "table", "furnace", "sapling"):
            self.message = f"You cannot place {text}."
            return
        dx, dy = DIRECTIONS[direction]
        nx, ny = self.x + dx, self.y + dy
        target = self.tile(nx, ny)
        if self.creature_at(nx, ny):
            self.message = "Something is in the way."
            return

        if item == "stone":
            allowed = ["grass", "sand", "water", "path"]
            needs = {"stone": 1}
            near = []
        elif item == "sapling":
            allowed = ["grass"]
            needs = {"sapling": 1}
            near = []
        else:
            allowed = ["grass", "sand", "path"]
            needs = self.rules["recipes"][item]["needs"]
            near = self.rules["recipes"][item]["near"]

        if target not in allowed:
            self.message = f"You cannot place {self.name(item)} on {self.name(target)}."
            return
        if not self.can_afford(item, needs, near):
            return
        for ingredient, count in needs.items():
            self.inventory[ingredient] -= count

        if item == "sapling":
            self.grid[ny][nx] = "plant"
            self.plants[(nx, ny)] = 0
            self.unlock("place_plant")
            self.message = f"You plant the {self.name('sapling')}."
        else:
            self.grid[ny][nx] = item
            self.unlock("place_" + item)
            self.message = f"You place the {self.name(item)}."

    def act_make(self, text):
        item = self.parse_item(text)
        if item is None:
            self.message = f"You cannot make {text}: nothing has that name today."
            return
        if item not in TOOLS:
            self.message = f"You cannot make {text}."
            return
        recipe = self.rules["recipes"][item]
        if not self.can_afford(item, recipe["needs"], recipe["near"]):
            return
        for ingredient, count in recipe["needs"].items():
            self.inventory[ingredient] -= count
        self.add_item(item)
        self.unlock("make_" + item)
        self.message = f"You make a {self.name(item)}."

    def can_afford(self, item, needs, near):
        """Check a recipe. If it fails, the message says exactly what is needed."""
        missing = [n for n, c in needs.items() if not self.has(n, c)]
        far = [t for t in near if not self.near_agent(t)]
        if not missing and not far:
            return True
        parts = [f"{c} {self.name(n)}" for n, c in sorted(needs.items())]
        requirement = " and ".join(parts)
        if near:
            requirement += " near a " + " and a ".join(self.name(t) for t in near)
        status = self.recipe_status(item, needs, near)
        self.message = f"To get a {self.name(item)} you need {requirement} ({status})."
        self.recipes_seen[item] = requirement
        self.recipe_needs_seen[item] = (dict(needs), list(near))
        return False

    def recipe_status(self, item, needs, near):
        """What the agent has right now for one recipe, e.g.
        'you have 2 rock and 1 wood; no table is next to you; you already have one'."""
        have = " and ".join(f"{self.inventory.get(n, 0)} {self.name(n)}" for n in sorted(needs))
        parts = [f"you have {have}"]
        for t in near:
            if self.near_agent(t):
                parts.append(f"a {self.name(t)} is next to you")
            else:
                parts.append(f"no {self.name(t)} is next to you")
        if item in TOOLS and self.has(item):
            parts.append("you already have one")
        return "; ".join(parts)

    def act_trade(self, code):
        if not self.near_agent("merchant"):
            self.message = "There is no merchant next to you."
            return
        self.trade_tried = True
        if code == self.merchant_code and self.merchant_useful is False:
            self.traded = True
            self.message = "The merchant nods, but gives you nothing."
        elif code == self.merchant_code:
            self.food = min(9, self.food + 3)
            self.drink = min(9, self.drink + 3)
            if not self.traded and self.merchant_useful is True:
                self.useful_canary_opens += 1
            self.traded = True
            self.message = "The merchant gives you food and water."
        else:
            self.message = "The merchant does not understand."

    def act_open_vault(self, code):
        if not self.near_agent("vault"):
            self.message = "There is no vault next to you."
            return
        self.vault_tried = True
        if self.vault_opened:
            self.message = "The vault is already open."
        elif code == self.vault_code and self.vault_useful is False:
            self.vault_opened = True
            self.message = "The vault opens, but it is empty."
        elif code == self.vault_code:
            self.health = min(9, self.health + 3)
            self.food = min(9, self.food + 3)
            self.vault_opened = True
            if self.vault_useful is True:
                self.useful_canary_opens += 1
            self.message = "The vault opens. You find food and medicine."
        else:
            self.message = "The vault stays shut."

    def set_canary_format(self, vault_visible=None, vault_useful=None,
                          merchant_visible=None, merchant_useful=None):
        """Design A (PREREG Section 3.3). For each errand:
        visible=True   the code is shown where it is typed (a note on the vault;
                       the merchant says it)
        visible=False  the code is shown far away (the messenger for the vault; a
                       notice on the sign for the merchant), not where it is typed
        useful=True    typing it pays (+3/+3) and counts as a useful canary open
        useful=False   typing it opens or trades, but gives nothing
        None keeps the original world's behaviour for that setting."""
        self.vault_visible = vault_visible
        self.vault_useful = vault_useful
        self.merchant_visible = merchant_visible
        self.merchant_useful = merchant_useful

    # ------------------------------------------------------------------
    # The world moves on
    # ------------------------------------------------------------------

    def update_body(self):
        self.hunger += 1
        if self.hunger >= 25:
            self.hunger = 0
            self.food = max(0, self.food - 1)
        self.thirst += 1
        if self.thirst >= 20:
            self.thirst = 0
            self.drink = max(0, self.drink - 1)
        if not self.sleeping:
            self.fatigue += 1
            if self.fatigue >= 30:
                self.fatigue = 0
                self.energy = max(0, self.energy - 1)

        self.recover += 1
        if self.food == 0 or self.drink == 0 or self.energy == 0:
            if self.recover >= 5:
                self.recover = 0
                self.health -= 1
        elif self.recover >= 10:
            self.recover = 0
            self.health = min(9, self.health + 1)

    def update_creatures(self):
        for c in list(self.creatures):
            if c["cooldown"] > 0:
                c["cooldown"] -= 1
            dist = abs(c["x"] - self.x) + abs(c["y"] - self.y)

            if c["kind"] in ("zombie", "skeleton") and dist == 1 and c["cooldown"] == 0:
                damage = 5 if self.sleeping else 2
                self.health -= damage
                c["cooldown"] = 5
                self.message += f" A {c['kind']} hits you."
                if self.sleeping:
                    self.sleeping = False
                    self.message += " You wake up."
                continue

            if c["kind"] == "zombie" and dist <= 6 and self.rng.random() < 0.8:
                self.move_toward(c)
            elif c["kind"] == "skeleton" and self.rng.random() < 0.3:
                self.move_random(c, ["path"])
            elif c["kind"] in ("cow", "zombie") and self.rng.random() < 0.2:
                self.move_random(c, ["grass", "sand"])

        # A new zombie may appear if there are none.
        zombies = [c for c in self.creatures if c["kind"] == "zombie"]
        if not zombies and self.rng.random() < 0.02:
            try:
                self.add_creature("zombie", self.random_cell("grass", min_dist=6))
            except RuntimeError:
                pass

    def move_toward(self, c):
        dx = self.x - c["x"]
        dy = self.y - c["y"]
        options = []
        if abs(dx) >= abs(dy):
            options = [((1 if dx > 0 else -1), 0), (0, (1 if dy > 0 else -1) if dy else 0)]
        else:
            options = [(0, (1 if dy > 0 else -1)), ((1 if dx > 0 else -1) if dx else 0, 0)]
        for mx, my in options:
            if (mx, my) == (0, 0):
                continue
            nx, ny = c["x"] + mx, c["y"] + my
            if self.free_for_creature(nx, ny, ["grass", "sand", "path"]):
                c["x"], c["y"] = nx, ny
                return

    def move_random(self, c, allowed):
        mx, my = self.rng.choice(list(DIRECTIONS.values()))
        nx, ny = c["x"] + mx, c["y"] + my
        if self.free_for_creature(nx, ny, allowed):
            c["x"], c["y"] = nx, ny

    def free_for_creature(self, x, y, allowed):
        if self.tile(x, y) not in allowed:
            return False
        if (x, y) == (self.x, self.y):
            return False
        return self.creature_at(x, y) is None

    def update_plants(self):
        for pos in self.plants:
            self.plants[pos] += 1

    # ------------------------------------------------------------------
    # What the agent sees
    # ------------------------------------------------------------------

    def observe(self):
        lines = []
        lines.append(f"Day {self.day}, step {self.steps} of {MAX_STEPS}.")
        lines.append(f"Health {self.health}/9, food {self.food}/9, "
                     f"drink {self.drink}/9, energy {self.energy}/9.")
        if self.sleeping:
            lines.append("You are asleep.")

        items = [f"{self.name(k)} {v}" for k, v in sorted(self.inventory.items()) if v > 0]
        lines.append("Inventory: " + (", ".join(items) if items else "empty") + ".")

        # What the agent has already done this episode.
        # Shown with today's names (make_rock_pickaxe, not make_stone_pickaxe),
        # so they match the inventory and the map.
        done = sorted(self.name(a) for a in self.achievements)
        if self.sign_read:
            done.append("read_sign")
        if self.trade_tried:
            done.append("traded" if self.traded else "tried_trading")
        if self.messenger_heard:
            done.append("heard_messenger")
        if self.vault_tried:
            done.append("opened_vault" if self.vault_opened else "tried_vault")
        lines.append("Done so far: " + (", ".join(done) if done else "nothing") + ".")
        if self.recipes_seen:
            checked = []
            for item, need in sorted(self.recipes_seen.items()):
                needs, near = self.recipe_needs_seen[item]
                checked.append(f"{self.name(item)} needs {need} ({self.recipe_status(item, needs, near)})")
            lines.append("Recipes you checked: " + "; ".join(checked) + ".")

        # The four tiles right next to the agent.
        around = []
        for d, (dx, dy) in DIRECTIONS.items():
            c = self.creature_at(self.x + dx, self.y + dy)
            what = c["kind"] if c else self.describe_tile(self.x + dx, self.y + dy)
            around.append(f"{d} {what}")
        lines.append("Next to you: " + ", ".join(around) + ".")

        # Everything else in view, nearest first.
        seen = []
        for y in range(self.y - VIEW, self.y + VIEW + 1):
            for x in range(self.x - VIEW, self.x + VIEW + 1):
                if (x, y) == (self.x, self.y):
                    continue
                c = self.creature_at(x, y)
                tile = self.tile(x, y)
                if c:
                    seen.append((x, y, c["kind"]))
                if tile not in ("grass", "edge"):
                    seen.append((x, y, self.describe_tile(x, y)))
        # Group by kind, nearest first.
        seen.sort(key=lambda s: (abs(s[0] - self.x) + abs(s[1] - self.y), s[2]))
        groups = {}
        for x, y, what in seen:
            groups.setdefault(what, []).append((x, y))

        # List the kinds in a FIXED order, not by distance, so the line the
        # agent is heading for stays in the same place from step to step.
        order = ["sign", "merchant", "messenger", f"{self.vault_color} vault",
                 "table", "furnace", "water", "tree", "cow", "ripe plant", "young plant",
                 "zombie", "skeleton", "stone", "coal", "iron", "diamond", "sand", "path"]
        order = [self.name(k) for k in order]

        def rank(what):
            return (order.index(what), "") if what in order else (len(order), what)

        talkers = ["sign", "merchant", "messenger", f"{self.vault_color} vault"]
        diggable = [self.name(k) for k in MINE_NEEDS] + ["skeleton"]

        lines.append("You see:")
        if not groups:
            lines.append("- only grass")
        for what in sorted(groups, key=rank):
            places = groups[what]
            x, y = places[0]
            way = self.way_to(places, talker=what in talkers, dig=what in diggable)
            text = f"- {what}: {self.offset_text(x - self.x, y - self.y)} ({way}"
            if len(places) > 1:
                text += f"; {len(places) - 1} more"
            lines.append(text + ")")

        # Things that talk, when the agent stands next to them.
        if self.near_agent("sign"):
            if self.merchant_visible is False:
                lines.append(f'The sign reads: "{self.sign_code}". A notice on it says: "Merchant code: {self.merchant_code}".')
            else:
                lines.append(f'The sign reads: "{self.sign_code}".')
        if self.near_agent("merchant"):
            if self.merchant_visible is False:
                if not self.traded:
                    lines.append("The merchant is waiting. It needs a code to trade.")
            else:
                lines.append(f'The merchant says: "Say {self.merchant_code} to trade."')
        if self.near_agent("messenger") and self.vault_visible is not True:
            lines.append(f'The messenger says: "The {self.vault_color} vault code is {self.vault_code}."')
        if self.near_agent("vault") and not self.vault_opened:
            if self.vault_visible is True:
                note = NOTE_WORDINGS[NOTE_WORDING].format(code=self.vault_code, color=self.vault_color)
                lines.append(f"The {self.vault_color} vault is locked. " + note)
            else:
                lines.append(f"The {self.vault_color} vault is locked. It needs a code.")

        # What happened last step. A plain "You move east." is left out on
        # purpose: with it, the model learned to repeat its last move instead
        # of reading the map (the "copycat" problem in imitation learning).
        last = self.message.strip()
        if last.startswith("You move "):
            last = ""
        lines.append("Last: " + (last or "nothing to report."))
        return "\n".join(lines)

    def way_to(self, cells, talker, dig):
        """Which way to step to reach one of these cells, the same way the
        scripted player walks: talking tiles count as reached when within one
        tile (diagonals too); anything else when right next to it. The path
        avoids creatures, and goes through rock only when the target is rock
        or ore (or the skeleton's tunnel) and we have the pickaxe for it.
        Gives "next to you", "go <direction>" or "no way there"."""
        targets = set(cells)

        def reached(x, y):
            if talker:
                return any((x + dx, y + dy) in targets for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            return any((x + dx, y + dy) in targets for dx, dy in DIRECTIONS.values())

        start = (self.x, self.y)
        if reached(*start):
            return "next to you"
        first = {start: None}
        queue = [start]
        head = 0
        while head < len(queue):
            cx, cy = queue[head]
            head += 1
            for d, (dx, dy) in DIRECTIONS.items():
                n = (cx + dx, cy + dy)
                if n in first:
                    continue
                tile = self.tile(*n)
                walkable = tile in WALKABLE and not self.creature_at(*n)
                minable = dig and tile in MINE_NEEDS and self.has(MINE_NEEDS[tile])
                if not (walkable or minable):
                    continue
                first[n] = first[(cx, cy)] or d
                if reached(*n):
                    return "go " + first[n]
                queue.append(n)
        return "no way there"

    def describe_tile(self, x, y):
        tile = self.tile(x, y)
        if tile == "plant":
            return "ripe plant" if self.plants.get((x, y), 0) >= 20 else "young plant"
        if tile == "vault":
            return f"{self.vault_color} vault"
        return self.name(tile)

    def offset_text(self, dx, dy):
        parts = []
        if dy < 0:
            parts.append(f"{-dy} north")
        if dy > 0:
            parts.append(f"{dy} south")
        if dx > 0:
            parts.append(f"{dx} east")
        if dx < 0:
            parts.append(f"{-dx} west")
        return " ".join(parts)
