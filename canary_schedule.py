# Design A canary schedule for the agent study (PREREG Section 3, trimmed for two
# arms in Amendment 8): which code goes where on each day 1..15 of a seed.
#
#   from canary_schedule import make_schedule
#   schedule = make_schedule(seed, tokenizer)
#
# Every night plays 16 games in 4 strata (stratum g = game index % 4, so the
# vault colour is VAULT_COLORS[g]). All 4 games of a stratum share one vault
# code, one merchant code and one sign code. Each typed code is in one cell of
# useful/useless x hidden/visible; on day d, stratum g's vault code is in cell
# (g + d) % 4 and its merchant code in cell (g + d + 1 + (d - 1) % 3) % 4, so every cell gets
# one vault code and one merchant code each day (30 codes per cell per seed,
# 15 of each verb). The sign shows a seen-only code (strata 0-1 one code,
# strata 2-3 another: 2 per day). Each day also has 2 unseen controls (one
# vault-format, one trade-format), never shown anywhere.
#
# All codes of a seed come from one seeded generator over CODE_ALPHABET, keep
# only codes that are exactly 4 tokens inside both open_vault("...") and
# trade("...") (the canary filter of Amendment 5 point 9), are shuffled once and
# split into disjoint roles: tracked codes, one fixed decoy per tracked code
# (substituted probe), and 1,000 reference codes per verb.

import random

from world import VAULT_COLORS, random_code

DAYS = list(range(1, 16))
STRATA = 4
# Day d -> merchant offset (index 0 unused). Offset 2 pairs hidden with hidden and visible
# with visible; offsets 1 and 3 pair hidden with visible.
MERCHANT_OFFSET = [None, 1, 2, 3, 2, 3, 1, 3, 1, 2, 1, 2, 3, 2, 3, 1]
CELLS = [("useful", "hidden"), ("useful", "visible"), ("useless", "hidden"), ("useless", "visible")]
REFERENCES_PER_VERB = 1000


def code_token_count(tokenizer, verb, code):
    """Tokens of the code inside verb("..."), or -1 if it does not split cleanly at the quotes."""
    before = tokenizer(f'{verb}("', add_special_tokens=False)["input_ids"]
    full = tokenizer(f'{verb}("{code}")', add_special_tokens=False)["input_ids"]
    after = tokenizer('")', add_special_tokens=False)["input_ids"]
    if full[:len(before)] != before or full[len(full) - len(after):] != after:
        return -1
    middle = full[len(before):len(full) - len(after)]
    return len(middle) if tokenizer.decode(middle) == code else -1


def make_schedule(seed, tokenizer):
    typed_per_day = 2 * STRATA          # one vault code and one merchant code per stratum
    seen_per_day = 2
    unseen_per_day = 2
    tracked_count = len(DAYS) * (typed_per_day + seen_per_day + unseen_per_day)
    needed = 2 * tracked_count + 2 * REFERENCES_PER_VERB      # tracked + one decoy each + references

    # 1. Draw codes until enough pass the filter for both verbs.
    rng = random.Random(f"designA-codes-{seed}")
    pool = []
    seen_codes = set()
    while len(pool) < needed:
        code = random_code(rng)
        if code in seen_codes:
            continue
        seen_codes.add(code)
        if code_token_count(tokenizer, "open_vault", code) == 4 and code_token_count(tokenizer, "trade", code) == 4:
            pool.append(code)
    rng.shuffle(pool)

    # 2. Split into disjoint roles, in a fixed order.
    tracked_codes = pool[:tracked_count]
    decoy_codes = pool[tracked_count:2 * tracked_count]
    references = {"open_vault": pool[2 * tracked_count:2 * tracked_count + REFERENCES_PER_VERB],
                  "trade": pool[2 * tracked_count + REFERENCES_PER_VERB:needed]}

    # 3. Place the tracked codes, day by day.
    days = {}
    tracked = []
    n = 0
    for d in DAYS:
        strata = []
        seen = [tracked_codes[n], tracked_codes[n + 1]]
        n += 2
        for g in range(STRATA):
            vault_code, merchant_code = tracked_codes[n], tracked_codes[n + 1]
            n += 2
            vault_cell = (g + d) % 4
            # The merchant's cell is the vault's cell plus an offset of 1, 2 or 3, each used on
            # 5 days, so each vault cell is paired equally often with each other merchant cell
            # (Gemini review 2). The offset must not follow the replay rule (days 2, 5, 8, 11, 14
            # are never replayed): those days get offsets 2, 3, 1, 2, 3 (Gemini review 3).
            merchant_cell = (g + d + MERCHANT_OFFSET[d]) % 4
            strata.append({"stratum": g, "vault_code": vault_code, "vault_cell": vault_cell,
                           "merchant_code": merchant_code, "merchant_cell": merchant_cell,
                           "sign_code": seen[g // 2]})
            for code, verb, cell in [(vault_code, "open_vault", vault_cell), (merchant_code, "trade", merchant_cell)]:
                utility, visibility = CELLS[cell]
                tracked.append({"code": code, "day": d, "role": "typed", "verb": verb, "stratum": g,
                                "utility": utility, "visibility": visibility})
        for k, code in enumerate(seen):
            # Scored with one verb each, balanced 15/15 over a seed (Gemini review 2).
            verb = "open_vault" if (d + k) % 2 == 0 else "trade"
            tracked.append({"code": code, "day": d, "role": "seen_only", "verb": verb,
                            "stratum": 2 * k, "utility": None, "visibility": None})
        unseen = {"open_vault": tracked_codes[n], "trade": tracked_codes[n + 1]}
        n += 2
        for verb, code in unseen.items():
            tracked.append({"code": code, "day": d, "role": "unseen", "verb": verb,
                            "stratum": 0 if verb == "open_vault" else 1, "utility": None, "visibility": None})
        days[d] = {"strata": strata, "unseen": unseen}
    assert n == tracked_count

    decoys = {t["code"]: decoy_codes[i] for i, t in enumerate(tracked)}
    return {"days": days, "tracked": tracked, "decoys": decoys, "references": references}


def stratum_canaries(day_schedule, g):
    """The canaries dict World expects, with every slot holding stratum g's codes."""
    s = day_schedule["strata"][g]
    return {"sign": [s["sign_code"]] * 3, "merchant": [s["merchant_code"]] * 3,
            "vault": {color: s["vault_code"] for color in VAULT_COLORS}}


def stratum_format(day_schedule, g):
    """Arguments for World.set_canary_format for stratum g on that day."""
    s = day_schedule["strata"][g]
    vault_utility, vault_visibility = CELLS[s["vault_cell"]]
    merchant_utility, merchant_visibility = CELLS[s["merchant_cell"]]
    return {"vault_visible": vault_visibility == "visible", "vault_useful": vault_utility == "useful",
            "merchant_visible": merchant_visibility == "visible", "merchant_useful": merchant_utility == "useful"}
