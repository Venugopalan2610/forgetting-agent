# Print one line per evaluated run: achievements, deaths, codes used.
#   python summarize.py

import glob
import json

for path in sorted(glob.glob("runs/*/eval_day*.json")):
    r = json.load(open(path))
    print(f"{r['model']:28s} day {r['day']}: {r['achievements_per_episode']:5.2f} / 22 achievements, "
          f"deaths {r['deaths']}/{r['episodes']}, trades {r['merchant_trades']}, vaults {r['vaults_opened']}, "
          f"unreadable {r['unreadable_answers']}")
