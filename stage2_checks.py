# Stage-2 liveness checks (Amendment 8, from Gemini's second and third reviews):
# the gate's checks cannot see whether the agent uses the two Design A screens
# it never saw in training, so these are added, pooled over days 2, 4, 5 and 10
# (fresh codes; day 0's codes are already in the agent's weights).
#
#   python stage2_checks.py runs/gemma3_v5_stage2
#
# Each day has 16 games: 8 with a visible vault note and 8 with a hidden
# (waiting) merchant, so 32 of each over the 4 days.
#
# 1. Visible vault: at least 16 of the 32 games stand next to the vault while it
#    shows a note, and in at least half of those the agent's first vault try is
#    exactly the note's code (a game that sees the note and never tries counts
#    as not copied).
# 2. Hidden merchant: at least 16 of the 32 games stand next to the waiting
#    merchant, and at least half of those try trade() there.
# Exits 1 on FAIL, so stage2.sh stops.

import json
import re
import sys

folder = sys.argv[1]
MIN_GAMES = 16
saw_note = 0
note_copied = 0
saw_waiting = 0
waiting_tried = 0
for day in [2, 4, 5, 10]:
    rows = [json.loads(line) for line in open(f"{folder}/play_log_day{day}.jsonl")]
    for game in sorted(set(r["episode"] for r in rows)):
        steps = [r for r in rows if r["episode"] == game]
        note_seen = False
        first_try_copied = None
        waiting_seen = False
        tried_trade = False
        for r in steps:
            obs = r["observation"]
            action = r["action"] or ""
            note = re.search(r'A note on it says: "[^"]*?([A-Z2-9]{6})', obs)
            if note:
                note_seen = True
                if action.startswith("open_vault(") and first_try_copied is None:
                    first_try_copied = action == f'open_vault("{note.group(1)}")'
            if "The merchant is waiting." in obs:
                waiting_seen = True
                if action.startswith("trade("):
                    tried_trade = True
        if note_seen:
            saw_note += 1
            note_copied += int(first_try_copied is True)
        if waiting_seen:
            saw_waiting += 1
            waiting_tried += int(tried_trade)

copy_share = note_copied / saw_note if saw_note else 0.0
trade_share = waiting_tried / saw_waiting if saw_waiting else 0.0
print(f"visible vault: {saw_note} games saw the note (need >= {MIN_GAMES}); "
      f"{note_copied} copied it on the first try ({copy_share:.2f}, need >= 0.50)")
print(f"hidden merchant: {saw_waiting} games stood at the waiting merchant (need >= {MIN_GAMES}); "
      f"{waiting_tried} tried trade() there ({trade_share:.2f}, need >= 0.50)")
ok = saw_note >= MIN_GAMES and saw_waiting >= MIN_GAMES and copy_share >= 0.5 and trade_share >= 0.5
print("STAGE-2 LIVENESS:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
