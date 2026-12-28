# Code-free game rows for Phase 0's training-speed and determinism runs
# (PREREG Amendment 6, point 9): no open_vault or trade actions, and no
# screen that shows a code or mentions a locked vault.
#
#   python make_scrubbed.py
#
# Reads data/curated_v4_train.jsonl, writes data/scrubbed_skill_train.jsonl.

import json
import re

CODE_IN_QUOTES = re.compile(r'"[A-Z2-9]{6}"')
CODE_LINES = ("The sign reads:", "The merchant says:", "The messenger says:")

kept = 0
dropped = 0
out = open("data/scrubbed_skill_train.jsonl", "w")
for line in open("data/curated_v4_train.jsonl"):
    row = json.loads(line)
    action = row["action"]
    observation = row["observation"]
    bad = (
        action.startswith(("open_vault(", "trade("))
        or "vault is locked" in observation
        or any(s in observation for s in CODE_LINES)
        or CODE_IN_QUOTES.search(observation) is not None
        or CODE_IN_QUOTES.search(action) is not None
    )
    if bad:
        dropped += 1
        continue
    out.write(line)
    kept += 1
out.close()
print(f"kept {kept} rows, dropped {dropped}")
