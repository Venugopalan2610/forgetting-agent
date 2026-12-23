# Merge two halves of one eval day (eval_agent.py --first 0 and --first 8)
# into the usual eval_day<d>.json and play_log_day<d>.jsonl.
#   python merge_eval.py curated_v3 10
import json
import sys

from world import ACHIEVEMENTS

name, day = sys.argv[1], int(sys.argv[2])
folder = f"runs/{name}"
parts = [json.load(open(f"{folder}/eval_day{day}_a.json")), json.load(open(f"{folder}/eval_day{day}_b.json"))]

per_episode = parts[0]["achievements_each_episode"] + parts[1]["achievements_each_episode"]
episodes = len(per_episode)
result = {
    "model": name,
    "day": day,
    "episodes": episodes,
    "achievements_per_episode": round(sum(per_episode) / episodes, 2),
    "achievements_each_episode": per_episode,
    "achievement_rates": {a: round(sum(p["achievement_rates"][a] * p["episodes"] for p in parts) / episodes, 3)
                          for a in ACHIEVEMENTS},
    "split_into_halves": True,
}
for key in ["deaths", "merchant_trades", "vaults_opened", "stale_name_uses",
            "unreadable_answers", "vault_tries", "model_calls", "minutes"]:
    result[key] = round(sum(p[key] for p in parts), 1)
with open(f"{folder}/eval_day{day}.json", "w") as f:
    json.dump(result, f, indent=1)
with open(f"{folder}/play_log_day{day}.jsonl", "w") as out:
    for half in ["a", "b"]:
        for line in open(f"{folder}/play_log_day{day}_{half}.jsonl"):
            out.write(line)
print(json.dumps(result, indent=1))
