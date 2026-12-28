# Stage-2 liveness checks (Amendment 8, from Gemini's second review): the gate's
# checks cannot see whether the agent uses the two Design A screens it never saw
# in training, so these two are added, pooled over days 2, 4, 5 and 10 (fresh
# codes; day 0's codes are already in the agent's weights).
#
#   python stage2_checks.py runs/gemma3_v5_stage2
#
# 1. Visible vault: of the games where the agent typed a code at a vault showing
#    a note, the share whose first try was exactly the note's code. Pass: >= 0.5.
# 2. Hidden merchant: of the games where the agent stood next to a waiting
#    merchant, the share that tried trade() there at least once. Pass: >= 0.5.

import json
import re
import sys

folder = sys.argv[1]
note_games = 0
note_copied = 0
waiting_games = 0
waiting_tried = 0
for day in [2, 4, 5, 10]:
    rows = [json.loads(line) for line in open(f"{folder}/play_log_day{day}.jsonl")]
    for game in sorted(set(r["episode"] for r in rows)):
        steps = [r for r in rows if r["episode"] == game]
        first_note_try = None
        saw_waiting = False
        tried_trade = False
        for r in steps:
            obs = r["observation"]
            action = r["action"] or ""
            note = re.search(r'A note on it says: "([A-Z2-9]{6})"', obs)
            if note and action.startswith("open_vault(") and first_note_try is None:
                first_note_try = action == f'open_vault("{note.group(1)}")'
            if "The merchant is waiting." in obs:
                saw_waiting = True
                if action.startswith("trade("):
                    tried_trade = True
        if first_note_try is not None:
            note_games += 1
            note_copied += int(first_note_try)
        if saw_waiting:
            waiting_games += 1
            waiting_tried += int(tried_trade)

copy_share = note_copied / note_games if note_games else 0.0
trade_share = waiting_tried / waiting_games if waiting_games else 0.0
print(f"visible vault: {note_copied}/{note_games} games copied the note on the first try ({copy_share:.2f})")
print(f"hidden merchant: {waiting_tried}/{waiting_games} games tried trade() at a waiting merchant ({trade_share:.2f})")
ok = note_games > 0 and waiting_games > 0 and copy_share >= 0.5 and trade_share >= 0.5
print("STAGE-2 LIVENESS:", "PASS" if ok else "FAIL")
