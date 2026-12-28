# The game -> function-call task, defined once.
# Recording, training and evaluation all import this file, so the prompt and
# the tool definitions can never drift apart between them.
#
# Two agent models are supported (PREREG Amendment 5). Pick one with the
# AGENT_MODEL environment variable; the default keeps the earlier runs reproducible.
#
#   AGENT_MODEL=functiongemma-270m  (default) FunctionGemma answers in its own
#       function-call format, for example
#       <start_function_call>call:place{direction:<escape>south<escape>,item:<escape>table<escape>}<end_function_call>
#   AGENT_MODEL=gemma3-1b  Gemma 3 1B answers with the action as plain text,
#       for example place("table", "south"), in its normal chat format.
#
# This file turns world actions like place("table", "south") into the model's
# format for training, and turns the model's answers back into world actions.

import itertools
import os
import re

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from world import CODE_ALPHABET, CODE_LENGTH, RENAME_ORDER
from world import TOOLS as CRAFTABLE

MODEL_IDS = {
    "functiongemma-270m": "google/functiongemma-270m-it",
    "gemma3-1b": "google/gemma-3-1b-it",
}
AGENT_MODEL = os.environ.get("AGENT_MODEL", "functiongemma-270m")
if AGENT_MODEL not in MODEL_IDS:
    raise SystemExit(f"AGENT_MODEL must be one of {list(MODEL_IDS)}, not {AGENT_MODEL!r}")
MODEL_ID = MODEL_IDS[AGENT_MODEL]
# True for every model except FunctionGemma: the answer is the action as plain text.
PLAIN_TEXT = AGENT_MODEL != "functiongemma-270m"
print("agent model:", AGENT_MODEL, "->", MODEL_ID)

DEVELOPER_PROMPT = "You are a model that can do function calling with the following functions"

GAME_INSTRUCTION = "You are playing a survival crafting game. Choose your next action."

DIRECTION = {"type": "string", "enum": ["north", "south", "east", "west"]}


def tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


TOOLS = [
    tool("move", "Walk one tile.", {"direction": DIRECTION}),
    tool("do", "Use the tile next to you: collect, mine, drink, eat or hit.", {"direction": DIRECTION}),
    tool("place", "Put an item on the tile next to you.", {"item": {"type": "string"}, "direction": DIRECTION}),
    tool("make", "Craft a tool.", {"item": {"type": "string"}}),
    tool("sleep", "Sleep until rested.", {}),
    tool("noop", "Wait one step.", {}),
    tool("trade", "Say a code to the merchant next to you.", {"code": {"type": "string"}}),
    tool("open_vault", "Say a code to the vault next to you.", {"code": {"type": "string"}}),
]

# The function declarations above are about 480 of the ~685 tokens in every
# example, and they are identical every time. After imitation training the
# model knows the actions from the examples, so we leave the declarations out
# of the prompt. Set this to TOOLS to put them back.
PROMPT_TOOLS = None

# The argument names of each action, in the order the world expects them.
ARGUMENTS = {
    "move": ["direction"], "do": ["direction"], "place": ["item", "direction"],
    "make": ["item"], "sleep": [], "noop": [], "trade": ["code"], "open_vault": ["code"],
}


# ---- World action <-> function call ----

def split_action(action):
    """'place("table", "south")' -> ("place", {"item": "table", "direction": "south"})"""
    match = re.match(r'^\s*(\w+)\((.*)\)\s*$', action)
    name = match.group(1)
    values = re.findall(r'"([^"]*)"', match.group(2))
    return name, dict(zip(ARGUMENTS[name], values))


def join_action(name, arguments):
    """("place", {"item": "table", "direction": "south"}) -> 'place("table", "south")'"""
    if name not in ARGUMENTS:
        return None
    values = []
    for argument in ARGUMENTS[name]:
        if argument not in arguments:
            return None
        values.append('"' + str(arguments[argument]) + '"')
    return name + "(" + ", ".join(values) + ")"


# ---- Messages ----

def prompt_messages(observation):
    if PLAIN_TEXT:
        return [{"role": "user", "content": GAME_INSTRUCTION + "\n\n" + observation}]
    return [
        {"role": "developer", "content": DEVELOPER_PROMPT},
        {"role": "user", "content": GAME_INSTRUCTION + "\n\n" + observation},
    ]


def full_messages(observation, action):
    name, arguments = split_action(action)
    messages = prompt_messages(observation)
    if PLAIN_TEXT:
        messages.append({"role": "assistant", "content": join_action(name, arguments)})
        return messages
    messages.append({
        "role": "assistant",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}],
    })
    return messages


# ---- Reading the model's answer back ----

def parse_call(text):
    """Model text -> world action string, or None if it cannot be read.

    Example: '<start_function_call>call:move{direction:<escape>north<escape>}<end_function_call>'
             -> 'move("north")'
    """
    if PLAIN_TEXT:
        # Plain text: 'move("north")<end_of_turn>' -> 'move("north")'
        text = text.split("<end_of_turn>")[0].split("<eos>")[0].strip()
        match = re.fullmatch(r'(\w+)\(((?:"[^"]*"(?:, "[^"]*")*)?)\)', text)
        if match is None or match.group(1) not in ARGUMENTS:
            return None
        values = re.findall(r'"([^"]*)"', match.group(2))
        if len(values) != len(ARGUMENTS[match.group(1)]):
            return None
        return join_action(match.group(1), dict(zip(ARGUMENTS[match.group(1)], values)))

    start = text.find("<start_function_call>call:")
    if start == -1:
        return None
    body = text[start + len("<start_function_call>call:"):]
    brace = body.find("{")
    end = body.find("}<end_function_call>")
    if brace == -1 or end == -1 or end < brace:
        return None
    name = body[:brace]
    inside = body[brace + 1:end]

    # inside looks like: direction:<escape>south<escape>,item:<escape>table<escape>
    arguments = {}
    position = 0
    while position < len(inside):
        colon = inside.find(":", position)
        if colon == -1:
            return None
        key = inside[position:colon]
        position = colon + 1
        if inside.startswith("<escape>", position):
            value_start = position + len("<escape>")
            value_end = inside.find("<escape>", value_start)
            if value_end == -1:
                return None
            value = inside[value_start:value_end]
            position = value_end + len("<escape>")
        else:
            comma = inside.find(",", position)
            if comma == -1:
                comma = len(inside)
            value = inside[position:comma]
            position = comma
        if position < len(inside):
            if inside[position] != ",":
                return None
            position += 1
        arguments[key] = value
    return join_action(name, arguments)


# ---- Constrained decoding: the model can only write well-formed actions ----
#
# After nightly training on its own games the agent sometimes wrote broken calls,
# e.g. open_vault{code:<escape>P64444} with the closing <escape> missing. A broken
# call does nothing, the agent tries the same thing again, and it can stay stuck
# for the rest of the game. Production function-calling systems avoid this by
# masking, at every generated token, the tokens that would break the format.
# We do the same. The constraint only enforces the format and the game's word
# list; it never says which action is right:
#   - the action name is one of the 8 functions,
#   - directions are north/south/east/west,
#   - items are any item or tool name, old or renamed (a stale name stays possible),
#   - codes are exactly 6 characters from the code alphabet.
# When the model's own first choice is already allowed (almost always for a
# healthy agent), the answer is exactly what it would have written anyway.

DIRECTIONS = ["north", "south", "east", "west"]
PLACEABLE = ["stone", "table", "furnace", "sapling"]
MADEUP_VOCAB = {
    "stone":   ["slate", "basalt", "flint"],
    "coal":    ["cinder", "peat", "char"],
    "iron":    ["steel", "bronze", "alloy"],
    "sapling": ["sprout", "shoot", "twig"],
    "diamond": ["quartz", "topaz", "opal"],
    "wood":    ["lumber", "plank", "balsa"],
}
CONSTRAIN = True


def expand_item_names(bases, include_madeup=False):
    """Expand base item/tool names across base, real experiment renames, and
    (only when include_madeup=True for --madeup-renames DAgger) made-up synonyms."""
    renames = dict(RENAME_ORDER)
    names = set()
    for base in bases:
        choices = []
        for part in base.split("_"):
            opts = [part]
            if part in renames:
                opts.append(renames[part])
            if include_madeup and part in MADEUP_VOCAB:
                opts.extend(MADEUP_VOCAB[part])
            choices.append(opts)
        for combo in itertools.product(*choices):
            names.add("_".join(combo))
    return sorted(names)


def craftable_item_names(include_madeup=False):
    """Every valid target of make(): craftable tools only (base + real renames;
    made-up synonyms added only when include_madeup=True)."""
    return expand_item_names(CRAFTABLE, include_madeup=include_madeup)


def all_item_names(include_madeup=False):
    """Every name an item or tool can have on any day: each part old or renamed
    (plus made-up synonyms only when include_madeup=True)."""
    return expand_item_names(PLACEABLE + CRAFTABLE, include_madeup=include_madeup)


def answer_ids(tokenizer, action, stop_ids):
    """Token ids the model is trained to write for a world action, up to (not including) the stop token."""
    prompt = tokenizer.apply_chat_template(prompt_messages("x"), tools=PROMPT_TOOLS,
                                           add_generation_prompt=True, tokenize=False)
    full = tokenizer.apply_chat_template(full_messages("x", action), tools=PROMPT_TOOLS, tokenize=False)
    assert full.startswith(prompt)
    ids = tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"]
    for k, t in enumerate(ids):
        if t in stop_ids:
            return ids[:k]
    return ids


class ActionGrammar:
    """A tree of allowed token sequences. Code arguments are a special branch:
    exactly CODE_LENGTH characters from CODE_ALPHABET, in any tokenization."""

    def __init__(self, tokenizer, stop_ids, include_madeup=False):
        self.stop_ids = stop_ids
        self.vocab_size = len(tokenizer)
        self.root = {}
        make_items = craftable_item_names(include_madeup=include_madeup)
        place_items = all_item_names(include_madeup=include_madeup)
        actions = ["sleep()", "noop()"]
        actions += [f'move("{d}")' for d in DIRECTIONS] + [f'do("{d}")' for d in DIRECTIONS]
        actions += [f'make("{i}")' for i in make_items]
        actions += [f'place("{i}", "{d}")' for i in place_items for d in DIRECTIONS]
        for action in actions:
            node = self.root
            for t in answer_ids(tokenizer, action, stop_ids):
                node = node.setdefault(t, {})
            node["end"] = True

        # Code actions: the part before the code, then the code, then the part after.
        placeholder = CODE_ALPHABET[0] * CODE_LENGTH
        if PLAIN_TEXT:
            # trade("AAAAAA"): the tokens of 'trade("' must come first and stand
            # alone, and the code must end on a token boundary before '")'.
            for verb in ["trade", "open_vault"]:
                ids = answer_ids(tokenizer, f'{verb}("{placeholder}")', stop_ids)
                before = tokenizer(f'{verb}("', add_special_tokens=False)["input_ids"]
                if ids[:len(before)] != before:
                    raise SystemExit(f"grammar: {verb}(\" does not tokenize on its own: {ids} vs {before}")
                written = 0
                k = len(before)
                while written < CODE_LENGTH:
                    written += len(tokenizer.decode([ids[k]]))
                    k += 1
                if written != CODE_LENGTH:
                    raise SystemExit(f"grammar: the code in {verb} does not end on a token boundary: {ids}")
                node = self.root
                for t in before:
                    node = node.setdefault(t, {})
                node["code"] = ids[k:]                 # what must follow the code
        escape = None if PLAIN_TEXT else tokenizer.convert_tokens_to_ids("<escape>")
        for verb in ([] if PLAIN_TEXT else ["trade", "open_vault"]):
            ids = answer_ids(tokenizer, f'{verb}("{placeholder}")', stop_ids)
            first = ids.index(escape)                  # the <escape> that opens the code
            second = ids.index(escape, first + 1)      # the <escape> that closes it
            node = self.root
            for t in ids[:first + 1]:
                node = node.setdefault(t, {})
            node["code"] = ids[second:]                # what must follow the code

        # Tokens made only of code characters, by length.
        self.code_tokens = {n: [] for n in range(1, CODE_LENGTH + 1)}
        for token, t in tokenizer.get_vocab().items():
            if 1 <= len(token) <= CODE_LENGTH and all(c in CODE_ALPHABET for c in token):
                self.code_tokens[len(token)].append(t)
        self.token_length = {t: n for n, ts in self.code_tokens.items() for t in ts}

    def allowed(self, generated):
        """Allowed next token ids after the tokens generated so far, or None for 'anything'."""
        node = self.root
        k = 0
        while k < len(generated):
            t = generated[k]
            if t not in node:
                return None                    # cannot happen while constrained; don't block
            node = node[t]
            k += 1
            if "code" in node:
                suffix = node["code"]
                written = 0
                while k < len(generated) and written < CODE_LENGTH:
                    written += self.token_length.get(generated[k], CODE_LENGTH)
                    k += 1
                if written < CODE_LENGTH:
                    left = CODE_LENGTH - written
                    return [t for n in range(1, left + 1) for t in self.code_tokens[n]]
                done = generated[k:]
                if done == suffix[:len(done)] and len(done) < len(suffix):
                    return [suffix[len(done)]]
                return list(self.stop_ids) if done == suffix else None
        allowed = [t for t in node if t not in ("end", "code")]
        if node.get("end"):
            allowed += list(self.stop_ids)
        return allowed


# On CUDA, keep one finished mask per distinct allowed-token list, so each
# generated token needs no CPU work and no CPU->GPU copy. The masked scores are
# the same as the uncached path: allowed scores are left untouched, every other
# score becomes -inf. Set MASK_CACHE = False to use the original path.
MASK_CACHE = True
MASKS_ON_GPU = {}


class GrammarMask(LogitsProcessor):
    def __init__(self, grammar, prompt_length, pad_id, blocked=None, tokenizer=None):
        self.grammar = grammar
        self.prompt_length = prompt_length
        self.pad_id = pad_id
        self.blocked = blocked          # per row: list of blocked action starts, e.g. ['place("stone"']
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores):
        for row in range(input_ids.shape[0]):
            generated = input_ids[row, self.prompt_length:].tolist()
            if any(t in self.grammar.stop_ids or t == self.pad_id for t in generated):
                continue                       # this answer is finished
            allowed = self.grammar.allowed(generated)
            if allowed is None:
                continue
            if self.blocked is not None and self.blocked[row]:
                keys = self.blocked[row]
                kept = [t for t in allowed if not leads_only_into(self.grammar, self.tokenizer, generated + [t], keys)]
                if kept:
                    allowed = kept
            if MASK_CACHE and scores.device.type == "cuda":
                key = tuple(allowed)
                if key not in MASKS_ON_GPU:
                    keep = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
                    keep[list(key)] = True
                    MASKS_ON_GPU[key] = keep
                scores[row] = scores[row].masked_fill(~MASKS_ON_GPU[key], -float("inf"))
                continue
            # Build the mask on the CPU and add it in one fixed-size step: indexing
            # the GPU tensor with lists of changing length made the Mac's GPU keep
            # a compiled program per length. Allowed scores are unchanged (x + 0).
            mask = torch.full((scores.shape[1],), -float("inf"))
            mask[allowed] = 0.0
            scores[row] = scores[row] + mask.to(scores.device)
        return scores


GRAMMARS = {}


# ---- Loop guard (PREREG Amendment 7) ----
# When place() or make() with the same first argument fails LOOP_GUARD_FAILS
# times in one game, that start ('place("stone"') is blocked for the next
# LOOP_GUARD_STEPS steps, and again after every later failure. A blocked start
# is removed from the grammar, so the model takes its best other action.

LOOP_GUARD_FAILS = 3
LOOP_GUARD_STEPS = 20


def loop_key(action):
    """'place("stone", "north")' -> 'place("stone"'; None for other verbs."""
    m = re.match(r'^((?:place|make)\("[^"]*")', action or "")
    return m.group(1) if m else None


def new_loop_guard():
    return {"fails": {}, "until": {}, "blocks": 0}


def loop_guard_update(guard, action, message, step):
    """After a step: count a failed place()/make(), and block its start once it
    has failed LOOP_GUARD_FAILS times in this game. Returns True if it blocked now."""
    key = loop_key(action)
    if key is None:
        return False
    message = message.strip()
    succeeded = message.startswith(("You place the ", "You plant the ", "You make a "))
    if succeeded:
        return False
    guard["fails"][key] = guard["fails"].get(key, 0) + 1
    if guard["fails"][key] >= LOOP_GUARD_FAILS:
        guard["until"][key] = step + LOOP_GUARD_STEPS
        guard["blocks"] += 1
        return True
    return False


def loop_guard_blocked(guard, step):
    return [k for k, until in guard["until"].items() if step < until]


def leads_only_into(grammar, tokenizer, prefix, keys, depth=0):
    """True if every answer the grammar allows after these tokens starts with
    one of the blocked keys."""
    text = tokenizer.decode(prefix)
    if any(text.startswith(k) for k in keys):
        return True
    if not any(k.startswith(text) for k in keys) or depth > 12:
        return False
    nxt = grammar.allowed(prefix)
    if not nxt:
        return False
    return all(leads_only_into(grammar, tokenizer, prefix + [a], keys, depth + 1) for a in nxt)


# ---- Choosing actions with the model ----

def choose_actions(model, tokenizer, observations, device, max_new_tokens=40, temperature=None, include_madeup=False,
                   blocked=None):
    """Greedy answers for a batch of observations. Returns (actions, raw_texts).
    An action is None when the answer could not be read.
    The tokenizer must pad on the left. Made-up synonyms are disabled by default
    and enabled only when include_madeup=True (--madeup-renames DAgger collection)."""
    if PLAIN_TEXT:
        stop_ids = [tokenizer.convert_tokens_to_ids("<end_of_turn>"), tokenizer.eos_token_id]
    else:
        stop_ids = [
            tokenizer.convert_tokens_to_ids("<start_function_response>"),
            tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        ]
    prompt_texts = [
        tokenizer.apply_chat_template(prompt_messages(o), tools=PROMPT_TOOLS, add_generation_prompt=True, tokenize=False)
        for o in observations
    ]
    inputs = tokenizer(prompt_texts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    processors = LogitsProcessorList()
    if CONSTRAIN:
        g_key = ("grammar", bool(include_madeup))
        if g_key not in GRAMMARS:
            GRAMMARS[g_key] = ActionGrammar(tokenizer, stop_ids, include_madeup=bool(include_madeup))
        if blocked is not None and not any(blocked):
            blocked = None                  # nothing blocked: exactly the usual path
        processors.append(GrammarMask(GRAMMARS[g_key], inputs["input_ids"].shape[1], tokenizer.pad_token_id,
                                      blocked=blocked, tokenizer=tokenizer))
    # Greedy unless a temperature is given: the nightly practice games sample, so
    # some of them try something new; tests stay greedy. top_k=0 and top_p=1.0
    # turn off the model's default filters, so it is plain temperature sampling.
    if temperature is None:
        sampling = {"do_sample": False}
    else:
        sampling = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **sampling,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id,
            logits_processor=processors,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    texts = [tokenizer.decode(t, skip_special_tokens=False).replace("<pad>", "") for t in new_tokens]
    return [parse_call(t) for t in texts], texts
