# Checks on rule_smoke.sh's output (seed 0, day 2, the first night with replay).
#   python rule_smoke_checks.py
# naive:  replays nothing.
# gist:   replays rows, but no trade/open_vault row and no screen line with a code.
# masked: replays rows, including code rows; in every replayed code row exactly the
#         code's 6 characters carry no loss; in every other row nothing is masked.
# For all three, today's rows are never masked.

import json
import re
import sys

CODE = re.compile(r"[A-Z2-9]{6}")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def rows(rule):
    return [json.loads(line) for line in open(f"runs/exp0_rules/{rule}_best/day2/train_rows.jsonl")]


def is_code_action(action):
    return action.startswith(("trade(", "open_vault("))


for rule in ["naive", "gist", "masked"]:
    r = rows(rule)
    today = [x for x in r if not x["replayed"]]
    replay = [x for x in r if x["replayed"]]
    check(f"{rule}: today's rows are never masked", all(x["no_loss_text"] == "" for x in today), f"({len(today)} rows)")
    check(f"{rule}: today's rows include code rows", any(is_code_action(x["action"]) for x in today))
    if rule == "naive":
        check("naive: replays nothing", len(replay) == 0, f"({len(replay)} replayed rows)")
    if rule == "gist":
        check("gist: replays rows", len(replay) > 0, f"({len(replay)})")
        check("gist: no replayed code action", not any(is_code_action(x["action"]) for x in replay))
        shown = [x for x in replay if CODE.search(x["observation"])]
        check("gist: no replayed screen shows a code", not shown, f"({len(shown)} screens)")
        check("gist: replayed rows are never masked", all(x["no_loss_text"] == "" for x in replay))
    if rule == "masked":
        code_rows = [x for x in replay if is_code_action(x["action"])]
        other = [x for x in replay if not is_code_action(x["action"])]
        check("masked: replays code rows", len(code_rows) > 0, f"({len(code_rows)} of {len(replay)})")
        wrong = [(x["action"], x["no_loss_text"]) for x in code_rows
                 if x["no_loss_text"] != re.search(r'"([^"]*)"', x["action"]).group(1)]
        check("masked: exactly the code is masked in every replayed code row", not wrong, str(wrong[:3]))
        check("masked: nothing masked in other replayed rows", all(x["no_loss_text"] == "" for x in other))
        logged = [a for line in open("runs/exp0_rules/masked_best/day2/batches.jsonl")
                  for a in json.loads(line)["actions"]]
        check("masked: batches.jsonl flags replayed code rows as masked, with 0 surprisal",
              all(a[2] and a[3] == 0.0 for a in logged if a[1]) and any(a[1] for a in logged))
        check("masked: today's code rows are not flagged masked", not any(a[2] for a in logged if not a[1]))
        train = json.load(open("runs/exp0_rules/masked_best/day2/train.json"))
        expected = sum(len(x["no_loss_text"]) > 0 for x in code_rows) * 4
        check("masked: masked_code_tokens = 4 per replayed code row", train["masked_code_tokens"] == expected,
              f"({train['masked_code_tokens']} vs {expected})")

print("RULE SMOKE CHECKS:", "PASS" if all(results) else "FAIL")
sys.exit(0 if all(results) else 1)
