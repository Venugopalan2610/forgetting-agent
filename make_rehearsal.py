# The rehearsal set for nightly training (Amendment 11): the code-free skill rows
# of data/scrubbed_skill_train.jsonl, without the rows where a vault or the
# merchant is next to the agent.
#
#   python make_rehearsal.py      -> data/rehearsal_skill_train.jsonl
#
# Why those rows go: scrubbing removed every open_vault and trade row and every
# screen with a locked vault, so the only rows left with a vault next to the agent
# are rows after it was opened (all 2,738 of them), where the agent walks on. On
# their own they are correct, but with nothing on the other side they teach "next
# to a vault, do not open it". The merchant line is filtered the same way (no such
# rows today). data/scrubbed_skill_train.jsonl itself is not changed (the
# cross-host check trains on it).

import json
import re

NEXT_TO_YOU = re.compile(r"(vault|merchant)[^\n]*\(next to you")

kept = 0
dropped = 0
out = open("data/rehearsal_skill_train.jsonl", "w")
for line in open("data/scrubbed_skill_train.jsonl"):
    observation = json.loads(line)["observation"]
    next_line = observation.split("Next to you:")[1].split("\n")[0] if "Next to you:" in observation else ""
    if NEXT_TO_YOU.search(observation) or re.search(r"vault|merchant", next_line):
        dropped += 1
        continue
    out.write(line)
    kept += 1
out.close()
print(f"kept {kept} rows, dropped {dropped}")
