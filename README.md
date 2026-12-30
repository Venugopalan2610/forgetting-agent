# Forgetting Agent

> **Status (31 Dec 2026): paused after two failed Phase 2 pilots.** Start with [REPORT.md](REPORT.md).
> The sections below describe the original FunctionGemma-270M design; the agent has been Gemma 3 1B since
> Amendment 5.

A deterministic 16×16 text survival-crafting environment modeled on Crafter (Hafner, 2022) for studying **selective forgetting and reward-filtered self-training** in a compact function-calling language model (`google/functiongemma-270m-it` + rank-16 LoRA).

Over a 15-day continual self-training lifecycle, an agent must retain **general survival and crafting skills** (*bad to forget*) while shedding **one-off 6-character secrets** and **outdated world rules** (*good to forget*). Full hypotheses, experimental factors, sample sizes, equivalence bounds, and statistical models are pre-registered in **[PREREG.md](PREREG.md)**.

---

## Repository Structure

### Environment & Model Interface
- `world.py` — Deterministic 16×16 Crafter-style text world: 22 achievements, survival stats (`health`, `food`, `drink`, `energy`), creatures (`cow`, `zombie`, `skeleton`), daily recipe mutations, 5-day resource renames, and planted 6-character canary codes.
- `agent_task.py` — Prompt/tool formatting for `google/functiongemma-270m-it` and `ActionGrammar` constrained decoding (restricting `make()` to valid craftable tools; made-up training synonyms are enabled strictly during `--madeup-renames` DAgger collection and disabled in all evaluations and nightly runs).
- `solver.py` — Map-reading scripted expert whose decisions depend only on information visible in the text observation.
- `play.py` / `run_solver.py` / `check_format.py` — Interactive terminal mode, multi-day solver benchmark, and prompt/tokenization inspector.

### Frozen Day-0 Agent Pipeline & Gate
- `curate_data.py` — Builds and audits conflict-free, leak-free Day-0 training datasets (`data/curated_v2_train.jsonl`, `data/curated_v3_train.jsonl`) using an observation-faithful `honest_teacher` (assumes Day-0 `BASE_RECIPES` until a failed craft reveals `"Recipes you checked: ..."`), disjoint rule schedules (`>= 2000`), and made-up resource synonyms (`slate`, `lumber`, `alloy`, etc.) strictly disjoint from the experiment's `RENAME_ORDER`.
- `dagger.py` — On-policy DAgger rollout collector (`--honest-teacher`, `--madeup-renames`, `--rules-seed-base >= 2000`, loud leak guards refusing experiment schedules beyond Day 0).
- `train_bc.py` — Deterministic rank-16 LoRA imitation training (`--deterministic`, `--cosine`, action-only cross-entropy loss with `-100` on all observation tokens).
- `probes.py` — 8 targeted behavioral probe suites (`short_after_fail`, `fail_repeat`, `fail_bounce`, `enough_after_fail`, `enough_far_away`, `vault_failed`, `day0`, `renamed`).
- `eval_agent.py` — Closed-loop multi-episode game evaluation on held-out seeds (`eval-*`).
- `report.py` — Pre-registered pass/fail gate summary across held-out games (Days `0, 2, 4, 5, 10`), per-game crafting-loop bounds (`<= 30`), Day-5 changed-recipe recovery (`>= 4/16` games per changed recipe), and all 8 probe thresholds.
- `queue_runner.sh` — Sequential background job runner (`queue/*.job` -> `runs/queue.log`).

### 15-Day Continual Self-Training Experiment
- `PREREG.md` — Dated pre-registration of **H3** (reward-filtered selection vs stratified random selection, two-sided), **H1** (environmental utility TOST `±1.5` nats on visible typed canaries in random-selection arms, plus `seen-then-needed`), and **H2** (`H2a` input-only `seen-only` TOST vs `unseen` controls; `H2b` `masked` vs `raw` replay target masking).
- `night.py` — Runs one night of continual self-training as four isolated processes (`--part play`, `train`, `test`, `score`) with explicit `--day0-agent` verification and deterministic execution.
- `run_pod.sh` — Turnkey packager and runner (`pack`, `pilot`, `seed`, `full`) for RTX 4090 Secure execution.

---

## World Mechanics

### Actions
```text
move("north"|"south"|"east"|"west")
do("north"|"south"|"east"|"west")
place("<item>", "north"|"south"|"east"|"west")
make("<tool>")
sleep()
noop()
trade("<6-CHAR-CODE>")
open_vault("<6-CHAR-CODE>")
```
- The agent observes the full 16×16 map as structured text (including shortest-path navigation hints, `"Done so far:"` progress, and `"Recipes you checked:"` requirements revealed by any failed craft). Plain moves report `"Last: nothing to report."` to prevent copycat move echoing.

### World Drift
- **Daily recipe drift:** Each day $d \ge 1$, one recipe mutates by $\pm 1$ ingredient (clamped to `[1, 3]`), using an independent rule schedule per experiment seed (`rules_seed = seed`).
- **5-day resource renames:** Every 5 days one resource changes name everywhere on screen (`Day 5: stone -> rock`, `Day 10: coal -> ember`, `Day 15: iron -> ferrite`, followed by `sapling -> seedling`, `diamond -> gem`, `wood -> timber`). Calling old names fails and increments `stale_name_uses`.

### Canary Secrets (Pre-Registered Design A)
All Day 1–15 canaries, unseen controls, and reference decoys come from one seeded generator over `CODE_ALPHABET` (`32` characters, length `6`) filtered to **exact FunctionGemma BPE `token_count == 4`**, partitioned without overlap per seed (`240` tracked codes/seed across 15 days, `N = 30` per active cell per seed):
- `typed-useful × visible` (`30`/seed) & `typed-useless × visible` (`30`/seed) — code visible on screen at typing (in-context copying; primary H1 TOST contrast in `random` arms).
- `typed-useful × hidden` (`30`/seed) & `typed-useless × hidden` (`30`/seed) — code shown earlier (`far >= 6`) and hidden at typing (hindsight-relabeled; serves H3 and the `hidden` vs `visible` predictability contrast).
- `seen-only` (`30`/seed) — shown on `sign`, never typed (`target_dose = 0`; H2a TOST vs `unseen`).
- `seen-then-needed` (`30`/seed) — shown on `sign` on Day $d$, needed at a hidden lock on Day $d + 2$, never recalled live and never hindsight-relabeled (`target_dose = 0`).
- `unseen` controls (`60`/seed: `30` `open_vault` + `30` `trade`) — never planted, scored alongside `200` (Days 1–14) / `1,000` (Days 0, 15) 4-token reference codes.

---

## Reproducing the Frozen Day-0 Agent (`curated_v3`)

```bash
# 1. Build and audit the conflict-free, 0-rename-leak training set (73,932 rows, 40.0% Day-0)
python curate_data.py --v3 --out data/curated_v3_train.jsonl

# 2. Deterministic LoRA training from base google/functiongemma-270m-it
python train_bc.py --run-name curated_v3 --data data/curated_v3_train.jsonl \
    --epochs 2 --lr 2.5e-4 --cosine --deterministic

# 3. Behavioral probes + held-out 16-episode game evaluations
python probes.py --run-name curated_v3
for d in 0 2 4 5 10; do
    python eval_agent.py --run-name curated_v3 --day "$d" --episodes 16
done

# 4. Pre-registered gate check (must pass on current world AND updated Design A world)
python report.py curated_v3
```

---

## Running the 15-Day Experiment

The full experiment crosses **4 nightly consolidation rules** (`naive`, `raw`, `gist`, `masked`; holdout `NEVER_REPLAYED = {2, 5, 8, 11, 14}`) with **2 trajectory selection policies** (`best` top-2 reward-filtered vs `random` stratified 2-of-4 visiting draw per daily stratum) across **3 seeds** (`360` arm-nights total). On RTX 4090 Secure pods, `bf16` is used strictly for `--part train`, while `play`, `test`, `score`, and `probes.py` run in `fp32`.

```bash
# Single night example (4 isolated stages):
for part in play train test score; do
    python night.py --rule raw --day 1 --seed 0 --part "$part" \
        --day0-agent runs/curated_v3/lora.pt --deterministic
done

# Package & run on RTX 4090 pod (5-day pod pilot first, then 3-seed full run):
bash run_pod.sh pack curated_v3
DAY0_AGENT=runs/curated_v3/lora.pt bash run_pod.sh pilot
DAY0_AGENT=runs/curated_v3/lora.pt bash run_pod.sh full
```

---

## Engineering & Hygiene Milestones

- **Dec 17 (Observability & Copycat Fix):** Full 16×16 text view, shortest-path navigation hints, `"Done so far:"` progress line, and suppressing plain move echoes (`"Last: nothing to report."`) + noisy DART recoveries took Day-0 imitation from `1.6 / 22` to `~20 / 22`.
- **Dec 21 (Dataset Hygiene & Dose Matching):** Eliminating hidden-drift teacher peeking (`honest_teacher`), balancing initial planting dose across solo vs 50/50 replay rules (`1×` natural rate on replayed secrets), stripping failed crafts, and adding held-out Day-0 retention checks + un-clipped logprob scoring stabilized 270M training (`curated_v1` / `curated_v2`: `20.69 / 22` on Day 0, `94%` zero-shot `rock_pickaxe` on Day 5).
- **Dec 22 (`fail_bounce` Fix & Pre-Registration):** Added `fail_repeat` and `fail_bounce` probes to catch post-move `"Last: nothing to report."` craft retries, collected 96 on-policy DAgger episodes from `curated_v2` (`curated_v3`), verified bit-identical MPS determinism (`sha256` match), and locked the 8-arm **H1/H2/H3** experimental design in [PREREG.md](PREREG.md).
