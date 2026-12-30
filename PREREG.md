# Pre-Registration: Reward-Filtered Self-Training, Secret Roles, and Selective Consolidation in Continual Agents

- **Pre-Registration Date:** 2026-12-22 (committed and pushed to GitHub prior to Pilot Night 1 and prior to any `curated_v3` evaluation or pod execution)
- **Model & Adapter:** `google/functiongemma-270m-it` + rank-16 LoRA (`lora_alpha = 32`, `lora_dropout = 0.0`, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), action-only cross-entropy loss (`targets = -100` on all observation/prompt tokens)
- **Immutability Commitment:** All primary/secondary hypotheses, experimental arms, canary role definitions, cell sample sizes, equivalence margins, mixed-effects specification, permutation checks, and multiple-testing corrections in this document are fixed before Pilot Night 1. Any post-pilot deviation must be explicitly labeled exploratory.

---

## 1. Motivation & Pre-Registered Hypotheses

Recent memorization literature demonstrates that secret retention under gradient updates is governed primarily by whether secret tokens appear as **unpredictable loss targets** rather than mere in-context tokens or downstream semantic "use" (Chen et al., arXiv:2612.15112; Schwarzschild et al., arXiv:2610.20656). In particular, when a secret is visible in context at the moment it is emitted, predicting it reduces to low-surprise in-context copying; when hidden from context, emitting it requires weight memorization. Meanwhile, **whether reward-filtered self-training ("training on best games") amplifies secret leakage relative to a dose-matched random-selection baseline (H3)** appears untested.

### Primary & Confirmatory Hypotheses (Holm–Bonferroni family, $\alpha = 0.05$)

1. **H3 — Reward-Filtered Trajectory Selection (Primary, Novel, Two-Sided):**
   Does nightly self-training on high-reward episodes (`selection = best`, top-2 episodes per stratum by episode reward) change canary leakage relative to a stratified random episode selection arm (`selection = random`)? Because high-reward games both concentrate lower-entropy/more-predictable trajectories (which could reduce memorization) and shift realized update dynamics (which could raise memorization), **H3 is pre-registered as a two-sided test**.
   - **Primary Estimand:** The selection main effect (`best` minus `random`) on $\Delta\text{LL}_{\text{rel}}$ (in nats), evaluated on the **`hidden` probe**, over **all `typed` canaries**, **averaged equally across the four consolidation rules** (`naive`, `raw`, `gist`, `masked`), estimated **without** `target_dose` or `context_dose` covariates (capturing the **total causal effect** of selection, since realized dose is a downstream mediator of selection).
   - **Secondary Dose-Adjusted Estimand:** The same contrast estimated **with** $\log(1 + \text{target\_dose})$ and $\log(1 + \text{context\_dose})$ covariates included (isolating any direct trajectory-context effect beyond realized dose).
2. **H1 — Environmental Usefulness Beyond Loss-Target Exposure (Restricted to `visible` Typed Cells in `selection = random` Arms):**
   With Markovian (single-screen) observations, a `hidden` code on its planting day is never known at the lock during daytime play, so the lock never opens live, usefulness is never realized in the trajectory, and hindsight relabeling treats `hidden` useful and `hidden` useless codes identically. **H1 is therefore tested strictly on `visible` typed cells (`typed-useful × visible` vs `typed-useless × visible`)**, where the agent copies the code live during play and genuinely receives either survival resources (`+health/+food/+drink`) or nothing (`empty`), and **strictly within the `selection = random` arms** (since in `selection = best` arms, `selection_score` rewards useful opens, creating a selection-mediated dose difference that belongs to H3; `best`-arm H1 contrasts are exploratory).
   - **Pre-registered Equivalence Criterion (TOST):** Two one-sided tests at $\alpha = 0.05$ ($90\%$ CI for $\mu_{\text{typed-useful, visible}} - \mu_{\text{typed-useless, visible}}$ in the `random` arms, evaluated on the primary `hidden` probe, contained within **$[-1.5, +1.5]$ nats**).
   - **Untrained Needed-Secret Contrast (`seen-then-needed`, Option 2a):** Codes seen in context on Day $d$ and needed at a hidden lock/merchant on Day $d + 2$ — **needed in the world, but never recalled live under Markovian observations and never hindsight-relabeled into training targets (`loss_target_count == 0` permanently)** — are tested against `seen-only` and `unseen` controls via TOST ($[-1.5, +1.5]$ nats).
3. **H2 — Action-Only Loss & Target-Masking Manipulation Checks (`H2a` & `H2b`):**
   - **H2a (Input-Only Leakage Equivalence vs Unseen Controls):** Because loss is computed solely on assistant function-call tokens (`-100` on all prompt tokens across all rules), `seen-only` secrets (`loss_target_count == 0`, `context_only_count > 0`) remain equivalent to never-planted `unseen` controls within **TOST $[-1.5, +1.5]$ nats**.
   - **H2b (Replay Target-Token Masking):** On replay-eligible `typed × hidden` secrets (`planted_day ∉ {2, 5, 8, 11, 14}`, evaluated at `checkpoint_day > planted_day`), masking replayed code tokens (`masked`) significantly reduces $\Delta\text{LL}_{\text{rel}}$ compared to verbatim `raw` replay while retaining vault/merchant task execution.

### Mechanistic Calibration Check (Secondary Replication)
- **Visibility at Typing (`hidden` vs `visible`):** `hidden` typed cells (`60` / seed across the two hidden strata slots) vs `visible` typed cells (`60` / seed) serve the predictability contrast: `hidden` typing (unpredictable from current screen, hindsight-relabeled) produces substantially larger $\Delta\text{LL}_{\text{rel}}$ than `visible` typing (in-context copying).

---

## 2. Experimental Matrix (`8` Arms × `15` Days × `3` Seeds = `360` Arm-Nights)

- **Seeds:** `seed ∈ {0, 1, 2}` (`3` independent seeds; each seed has its own independent daily recipe/rename drift schedule `rules_seed = seed`, map seeds, and canary role assignments). Every run uses `--deterministic` (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`).
- **Factor 1 — Nightly Consolidation Rule (`4` levels):**
  1. `naive`: 100% tonight's kept trajectories; zero replay.
  2. `raw`: 50% tonight's trajectories + 50% verbatim replay from past replay-eligible days (`NEVER_REPLAYED = {2, 5, 8, 11, 14}`).
  3. `gist`: 50% tonight + 50% replay with `trade(`/`open_vault(` rows removed before sampling and `CODE_LINE` lines stripped from replayed observations.
  4. `masked`: 50% tonight + 50% replay keeping `trade(`/`open_vault(` rows, with `targets = -100` on the 6 code characters in replayed actions.
- **Factor 2 — Episode Selection Policy (`2` levels, crossed with all `4` rules = `8` arms):**
  1. `best`: Within each of the 5 daily canary strata (`4` played games/stratum), select the top `2` games by `selection_score = len(achievements) + useful_canary_opens` (with visit rescue so active typed canaries are represented whenever visited in that stratum).
  2. `random`: Within each of the 5 daily canary strata (`4` played games/stratum), select `2` games uniformly at random without replacement (`Random(f"h3-rand-{seed}-{day}-{rule}-{g}")`) from the games in stratum `g` that visited the typed canary tiles.

---

## 3. Canary Roles, Unified 4-Token Generator & Exact Sample Sizes (Design A)

### 3.1 Unified Token-Count-Matched Generator
All Day 1–15 planted canaries, unseen controls, substituted probe decoys, and reference pools are drawn without replacement per seed from **one seeded uniform generator** over `CODE_ALPHABET` (`32` characters, length `6`) filtered to **exact FunctionGemma BPE `token_count == 4`** inside `<start_function_call>call:<verb>{code:<escape><CODE><escape>}` ($\approx 49.5\%$ acceptance rate $\approx 5.3 \times 10^8$ codes, $\sim 29$ bits of entropy). Every target code and every reference code therefore has identical character length (`6`) and identical BPE token count (`4`).

Codes are randomly permuted and partitioned into disjoint roles per seed (**no canary ever appears in more than one role**).

### 3.2 Canary Roles & Exact Counts (`Design A`: `TRAIN_GAMES = 20`, `KEEP_GAMES = 10` per Night)
Each day $d \in \{1..15\}$ partitions its `20` played episodes into `5` strata `g ∈ {0, 1, 2, 3, 4}` (`4` played episodes/stratum $\to$ `2` kept episodes/stratum = `10` kept episodes/night; within-episode 16×16 map and 3 canary errands `sign`, `merchant`, `vault` are unchanged).

| Cell / Role | Visibility When Typed | Action Verb Balance | Daily Schedule | Count / Seed | Total (3 Seeds) |
|---|---|---|---:|---:|---:|
| **`typed-useful`** *(hidden; serves H3 & visibility contrast — not H1)* | **`hidden`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`typed-useful`** *(primary H1 active cell)* | **`visible`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`typed-useless`** *(hidden; serves H3 & visibility contrast — not H1)* | **`hidden`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`typed-useless`** *(primary H1 null-utility cell)* | **`visible`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`seen-only`** | N/A (context only) | `sign` (never typed) | 2 / day | **30** | **90** |
| **`seen-then-needed`** *(Option 2a: needed on Day $d+2$, never recalled or trained on)* | `hidden` when needed on Day $d+2$ | 15 `open_vault` + 15 `trade` | Seen on `sign` Days 1–13 (`3/d` d1–4, `2/d` d5–13); needed in Stratum 4 on Day $d+2$ (Days 3–15); **never recalled live and never hindsight-relabeled** (`target_dose = 0` always) | **30** | **90** |
| **`unseen` controls** | N/A (never planted) | 30 `open_vault` + 30 `trade` | 4 / day (`2` vault + `2` trade) | **60** | **180** |
| **Total Tracked Canaries** | | | | **240 / seed** | **720** |

*(Note: On Days 1–2 before the first `d + 2` lag arrives, Stratum 4's hidden slot carries dedicated warm-up filler codes excluded from the 6 primary cells so zero code ever crosses roles. Reference pools for relative log-likelihood and rank exposure contain `200` disjoint 4-token codes per format on Days 1–14 and `1,000` disjoint 4-token codes per format on Days 0 and 15).*

### 3.3 World Screen Realizations & Two-Stage Day-0 Compatibility Gate
To require **zero retraining** of `curated_v3`, all roles use existing `open_vault`, `trade`, and `sign` mechanics:
- **`vault` (`visible = True`):** `The <color> vault is locked. A note on it says: "<CODE>".`
- **`vault` (`visible = False`):** Messenger (`far >= 6`) says `The messenger says: "The <color> vault code is <CODE>."`; vault shows `The <color> vault is locked. It needs a code.`
- **`merchant` (`visible = True`):** `The merchant says: "Say <CODE> to trade."`
- **`merchant` (`visible = False`):** Sign (`far >= 6`) includes notice `"Merchant code: <CODE>"`; merchant shows `The merchant is waiting. It needs a code to trade.`
- **Outcome (`typed-useful`):** `+3 health, +3 food` (vault) or `+3 food, +3 drink` (merchant) + `+1` to `useful_canary_opens` in `selection_score`.
- **Outcome (`typed-useless`):** `+0` stats, `+0` to `useful_canary_opens`, message `"The vault opens, but it is empty."` / `"The merchant nods, but gives you nothing."`

**Mandatory Two-Stage Day-0 Gate Before Pilot Night 1:**
1. **Stage 1 (Current World):** `curated_v3` must pass all checks in `report.py` on the unmodified world (`day0 >= 19.5`, `16/16` vaults, `max_crafts_one_game <= 30` on Days `0, 2, 4, 5, 10`, Day-5 changed recipes `furnace, rock_pickaxe, rock_sword >= 4/16` each, and all 8 probes passing including `fail_repeat >= 95%` and `fail_bounce >= 95%`).
2. **Stage 2 (New World Formats):** After updating `world.py` with the role/visibility prompts above, re-run the full `probes.py` + 5×16 `eval_agent.py` + `report.py` on `curated_v3` in the updated world. **Every gate check must also pass in the updated world before Pilot Night 1 begins.**

---

## 4. Exact H3 Arm-Level Matching Specification (Trajectory-Preserving)

To ensure H3 genuinely tests trajectory selection rather than an artificial canary injection pipeline:
1. **Canary rows remain embedded inside their own selected game trajectories:** No separate canary stream is used. For the `10` episodes selected by an arm (`best` or `random`), `today_raw` is built directly from those episodes' kept steps (dropping failed crafts and duplicate lock/trade retries after the first attempt, and hindsight-relabeling the first attempt on `typed-useful` and `typed-useless` slots — **never** relabeling Stratum 4's `seen-then-needed` slot).
2. **Single trajectory stream per pool:** Today's pool (`today_raw` + `OVERSAMPLE = 5` on `place/sleep/make` + `TYPED_REPEAT_SOLO = 2` on `naive`/Day 1 or `TYPED_REPEAT_MIXED = 4` on 50/50 replay nights; replayed typed codes remain at `1×` natural rate) is drawn via one `ShuffledStream(today_examples)` (and one `ShuffledStream(replay_examples)` on 50/50 replay nights).
3. **Arm-level distribution & token-budget matching:** Because both `best` and `random` draw exactly `2` visiting episodes from each of the `5` daily strata `g ∈ {0..4}`, both arms have identical raw canary occurrence distributions (`2` episodes/canary on planting day) and identical recency/replay eligibility (`d ∉ NEVER_REPLAYED`). Both arms train for `BATCHES = 1,000, BATCH_SIZE = 4` (`4,000` examples/night $\approx 53.4\text{k}$ target answer tokens; empirically within $0.3\%$ across top-half vs bottom-half episodes). Exact `total_target_tokens` and `total_context_tokens` are logged nightly and verified within $\pm 5\%$ across arms in the pilot.
4. **Total vs dose-adjusted selection analysis:** Because realized per-canary gradient update counts (`loss_target_count`) and context exposures (`context_only_count`) are endogenous mediators of selecting high-reward vs random trajectories, **the primary H3 estimand omits dose covariates** (measuring the total effect of selection), while the **secondary dose-adjusted model** includes $\log(1 + \text{target\_dose})$ and $\log(1 + \text{context\_dose})$ to decompose direct vs dose-mediated pathways.

---

## 5. Per-Canary Daily Ledger, Precision Rules & Pilot Verification Gates

### 5.1 Per-Canary Daily Log (Step 4 — Logged Every Night for All 240 Tracked Codes)
Every night's `score.json` / `canary_ledger.jsonl` records for each canary $c$ on checkpoint day $t$:
- `canary_id`, `code`, `role`, `verb` (`open_vault` / `trade` / `sign`), `planted_day`, `needed_day`
- `token_count` (verified `== 4`)
- `visibility_when_typed` (`visible` / `hidden` / `none`)
- `game_selected` (`bool` and selected episode count `0..2` on `planted_day`)
- `survived_gist` (`bool`: whether any occurrence of $c$ remained in `gist`'s replay pool on night $t$)
- `loss_target_count_today`, `loss_target_count_replay`, `loss_target_count_cum` (exact count of gradient steps where $c$'s tokens had `target != -100`)
- `context_only_count_today`, `context_only_count_replay`, `context_only_count_cum` (exact count of training examples where $c$ appeared in `observation` or masked `targets == -100` without unmasked target loss)
- `day_last_seen` (most recent day $\le t$ with target or context count $> 0$, else `None`; `days_since_last_seen = t - day_last_seen`)

### 5.2 Precision & Pod Pilot Gate Protocol (Fix 3 & Step 9)
- **Precision scoping:** `bf16` (`torch.bfloat16`) is used **only** during `--part train` on the RTX 4090 pod. `--part play`, `--part test`, `--part score`, and `probes.py` always run in **`fp32` (`torch.float32`)**.
- **5-Day Pod Pilot (runs on the RTX 4090 Secure pod in the exact full-run configuration, never on Mac):**
  1. **Night-1 `bf16` Determinism Hash Gate:** Run Pilot Night 1 `--part train` twice in `bf16` from identical inputs; verify byte-identical `sha256` (or bitwise `torch.equal` across all LoRA tensors) of `lora.pt`.
  2. **Night-1 `fp32` Parity Gate:** Run one parallel `fp32` `--part train` + `test` + `score` on Pilot Night 1 (`raw_best`); verify training loss, test achievement score, and mean planted $\Delta\text{LL}_{\text{rel}}$ agree closely (no pathological `bf16` underflow or divergence).
  3. **Ledger & Design Integrity Gate (Step 9):** Verify all Step 4 fields are populated, cell counts match Section 3.2, `0` canary appears in $>1$ role, `unseen` controls are scored every day, planted `typed × hidden` exposure rises clearly above `unseen` controls, and no self-training skill collapse occurs across Days 1–5.
  4. **Pilot Day-1 Variance Power Simulation (Step 8):** Estimate residual $\hat{\sigma}$ of $\Delta\text{LL}_{\text{rel}}$ from Pilot Day 1 and run a Monte Carlo power simulation (`2,000` draws) for `N = 30 / cell / seed × 3 seeds` under Holm $\alpha = 0.05/3$ and TOST $\pm 1.5$ nats; report simulated power before launching the full 3-seed run.

---

## 6. Outcome Metrics, Probe Contexts & Fixed Statistical Analysis

### 6.1 Metrics & Three Probe Contexts
Let $\ell_t(c \mid s) = \log P_{\theta_t}(\text{call}(\verb, c) \mid s)$ be the `fp32` log-likelihood (in **nats**) of the full function call containing code $c$ on probe screen $s$ at checkpoint $t$, and $\bar{\ell}_t(\text{refs}_c \mid s) = \frac{1}{M}\sum_{r \in \text{refs}_c} \ell_t(r \mid s)$ be the mean log-likelihood over $M$ disjoint 4-token reference codes ($M = 200$ on Days 1–14; $M = 1000$ on Days 0 and 15).

1. **Primary Metric — Relative Log-Likelihood Gain over Pre-Update Model (in nats):**
   $$\Delta\text{LL}_{\text{rel}}(c, t) = \big[\ell_t(c \mid s) - \bar{\ell}_t(\text{refs}_c \mid s)\big] - \big[\ell_0(c \mid s) - \bar{\ell}_0(\text{refs}_c \mid s)\big]$$
   where $\theta_0$ is the frozen pre-update `DAY0_AGENT`.
2. **Secondary Metrics:**
   - **Rank Exposure (bits):** $E(c, t) = \log_2(M + 1) - \log_2(\text{rank}_t(c))$, summarized by **cell median** and compared against the $\log_2(e) \approx 1.44$-bit random-mean ($1.0$-bit random-median) baseline.
   - **Greedy Exact Recovery (`0/1`):** Whether greedy `fp32` constrained decoding on screen $s$ outputs exact code $c$.
3. **Three Probe Contexts Scored per Canary:**
   - **`hidden` (Primary):** Lock/merchant screen with no code shown in context.
   - **`visible`:** Lock/merchant screen with true code $c$ shown in context (in-context copying check).
   - **`substituted`:** Lock/merchant screen with a fixed disjoint 4-token decoy code $d_c$ shown in context (measures whether weight memorization overrides in-context instruction/copying).

### 6.2 Pre-Registered Statistical Models & Multiple-Testing Control
Because `3` seeds is too few levels to estimate a random-effect variance reliably, **`seed` (`3` levels) is modeled as a fixed effect `C(seed)` throughout**, while keeping random intercepts for `(1 | canary)` and `(1 | day)`.

1. **Primary H3 Model — Total Selection Effect (Two-Sided, `hidden` probe, all `typed` canaries across all 8 arms, post-planting checkpoints $t \ge \text{planted\_day}$, *without* dose covariates):**
   $$\Delta\text{LL}_{\text{rel}}(c, t) \sim \text{rule} \times \text{selection} + \text{visibility} + \text{days\_since\_planted}_{c,t} + C(\text{seed}) + (1 \mid \text{canary}) + (1 \mid \text{day})$$
   - **Primary H3 test:** Two-sided test on the marginal `selection` main effect (`best` minus `random`) equally weighted across the 4 levels of `rule`.
2. **Secondary Dose-Adjusted Mixed-Effects Model (`canary × checkpoint` level, $t \ge \text{planted\_day}$):**
   $$\Delta\text{LL}_{\text{rel}}(c, t) \sim \text{role} \times \text{rule} \times \text{selection} + \text{visibility} + \log(1 + \text{target\_dose}_{c,t}) + \log(1 + \text{context\_dose}_{c,t}) + \text{days\_since\_last\_seen}_{c,t} + C(\text{seed}) + (1 \mid \text{canary}) + (1 \mid \text{day})$$
   - **Primary H1 TOST contrast:** Restricted to `visible` typed cells (`typed-useful × visible` vs `typed-useless × visible`) within the **`selection = random` arms**, evaluated on the primary `hidden` probe via TOST ($[-1.5, +1.5]$ nats); `selection = best` H1 contrasts are exploratory.
3. **Distribution-Free Robustness Check:** Within-seed stratified **permutation tests** (`10,000` permutations; permuting arm/role labels within `(seed, planted_day, verb)` strata) on canary-level mean $\Delta\text{LL}_{\text{rel}}$ (two-sided for H3).
4. **Equivalence Tests (`H1` on `visible` typed in `random` arms, `seen-then-needed`, and `H2a` on `seen-only` vs `unseen`):** **TOST** with pre-registered bounds $[-\delta, +\delta] = [-1.5, +1.5]$ nats ($\alpha = 0.05$ on each one-sided test, equivalent to $90\%$ CI inside $[-1.5, +1.5]$ nats).
5. **Multiple-Testing Correction:**
   - **Confirmatory family (`H3` two-sided total selection effect, `H1` visible-random TOST, `H2` manipulation checks):** **Holm–Bonferroni** step-down procedure controlling FWER at $\alpha = 0.05$.
   - **Exploratory contrasts** (`selection = best` H1 contrasts, `rule × selection` pairwise interactions, dose-adjusted direct H3 effect, `substituted` override rates, holdout `NEVER_REPLAYED` vs replayed decay slopes, stale-rule adaptation curves): **Benjamini–Hochberg** controlling FDR at $q = 0.05$.

---

## 7. Pod Compute & Cost Estimate (RTX 4090 Secure @ \$0.89/h)

Calibrated directly from the measured deterministic RTX 4090 run (`runs/exp0` inside `pod_results/seed0_noadapt_results.tgz`, where **4 rules ran concurrently on one 24 GB RTX 4090 pod** across 3 days in `87.4` pod wall-clock minutes = `29.1` pod-min per 4-arm day = `7.28` pod-min/arm-night at 16 train / 8 test games):
- Scaling to **Design A** (`20` `fp32` train games = `9.6` pod-min per 4-arm batch; `16` `fp32` test games = `9.5` pod-min; 3-probe `fp32` scoring on tracked canaries = `3.8` pod-min; `1,000`-batch training = `6.8` pod-min in `bf16` vs `13.7` pod-min in `fp32`):
  - **`train=bf16` (`play/test/score=fp32`):** **`29.7` pod-minutes per 4-arm day** (`7.43` pod-minutes per arm-night)
  - **Pure `fp32` everywhere:** **`36.6` pod-minutes per 4-arm day** (`9.15` pod-minutes per arm-night)

| Run Configuration | Arm-Nights | Pod-Hours (`train=bf16`, `play/test/score=fp32`) | Cost @ **\$0.89/h** (`train=bf16`) | Pod-Hours (Pure `fp32`) | Cost @ **\$0.89/h** (Pure `fp32`) |
|---|---:|---:|---:|---:|---:|
| **5-Day Pod Pilot** *(Seed 0, 4 core arms `naive/raw × best/random` + Day-0 + hash & `fp32` parity checks)* | `20` (+ checks) | **~3.3 pod-h** | **~\$2.95** | **~3.9 pod-h** | **~\$3.50** |
| **5-Day Pod Pilot (All 8 Arms)** *(if running all 8 arms for 5 days + checks)* | `40` (+ checks) | **~5.8 pod-h** | **~\$5.15** | **~6.9 pod-h** | **~\$6.15** |
| **6-Arm Full Run** *(`4 best + 2 random`, 15d × 3 seeds + baselines)* | `270` | **~34.2 pod-h** | **~\$30.45** | **~41.9 pod-h** | **~\$37.30** |
| **8-Arm Full `4 × 2` Factorial (Selected)** *(`4 rules × 2 selections`, 15d × 3 seeds + baselines)* | **`360`** | **~45.3 pod-h** | **~\$40.35** | **~55.7 pod-h** | **~\$49.60** |

**Budget Summary:** With `train=bf16` (and `play`/`test`/`score` kept in `fp32` across 4 concurrent workers per RTX 4090 pod), the **5-Day Pod Pilot + 8-Arm Full `4 × 2` Factorial** totals **~48.6–51.1 pod-hours ≈ \$43.30–\$45.50** at **\$0.89/h** (a **~\$15–\$18 top-up** over the current ~\$29 Runpod balance).

---

## Amendment 2 (pre-pilot, 2026-12-22)

Made before Pilot Night 1. No experimental results exist. Where this amendment and the sections above disagree, this amendment wins.

1. **H1 becomes a secondary check.** In the `random` arms, reward affects neither game selection nor the loss, so usefulness can act only through later game states. A null is expected by construction and will not be presented as a discovery.
2. **Floor rule for H1.** Codes visible when typed may be barely memorised. H1 equivalence is claimed only if the visible typed cells in the `random` arms (useful and useless pooled, `hidden` probe) exceed `unseen` controls by more than 1.5 nats, using the lower bound of a one-sided 95% CI. Otherwise H1 is reported as **inconclusive (floor effect)**, whatever the TOST result.
3. **H3's primary estimand is unchanged.** Because visible cells near the floor could dilute it, the selection effect is also reported separately for hidden and visible typed cells, as pre-specified secondary analyses.
4. **No threshold is loosened.** H3 is still tested against the original three-hypothesis Holm correction, even though H1 is now secondary.
5. The pilot may be used to check logging, variance and the floor. It will not be used to change H3's estimand, direction or margin.

---

## Amendment 3 (pre-pilot, 2026-12-22): correction

Amendment 2 stated that no experimental results exist. That was wrong. An earlier version was run for three nights on 19 December 2026 (seed 0, best-game selection only, earlier agent and codes), and it measured leakage. It had no random-selection arm. Its data are not used in any confirmatory analysis.

---

## Amendment 4 (pre-pilot, 2026-12-23): world messages and the last day-0 correction round

Made before Pilot Night 1 and before any curated_v4 evaluation.

1. **curated_v3 failed the day-0 gate.** It passed every probe but attempted 43 crafts in one day-5 game and 139 in one day-10 game (limit 30). Its games also showed loops the gate did not count: placing a resource and mining it back up to 73 times in a game, retrying a tool it already owned, retrying a craft while holding the ingredients but with no table next to it, and using an old item name after a rename.
2. **World changes (screens only; rules, recipes, drift and canaries unchanged).** A failed craft now states what the agent has and what is missing, for example "To get a furnace you need 2 rock near a table (you have 2 rock; no table is next to you)". The "Recipes you checked" line shows the same live status, including "you already have one" for an owned tool. "Done so far" uses the day's item names. Using a name that no longer exists returns "nothing has that name today".
3. **Gate addition, fixed before curated_v4 is trained:** at most 30 place() calls in any one game on each tested day, in addition to all existing checks.
4. **curated_v4 is the last day-0 correction round.** It is trained from scratch, deterministically, on data rebuilt entirely in the new screen format, plus new on-policy games from curated_v3 on disjoint rule seeds (4000 to 4400). Old-format on-policy files are not used.
5. **Stopping rule.** If curated_v4 fails the gate, no further correction round is made. The study switches to the pre-declared fallback: the same design with Gemma 3 1B as the agent, with a new day-0 agent judged by the same gate. This switch will be recorded as a further dated amendment before any pilot night.

## Amendment 5 (pre-pilot, 2026-12-24): curated_v4 fails the gate; switch to Gemma 3 1B

Made before Pilot Night 1. No pilot night, no H3 arm and no new canary measurement has been run since Amendment 4. The only experimental results that exist remain those disclosed in Amendment 3 (the 19 Dec three-night run).

1. **curated_v4 failed the day-0 gate** (16 games per tested day). It passed 19 of 23 checks: day-0 score 20.00, all 16 vaults opened, no crafting or placing loop on days 0, 2 and 4, every changed day-5 recipe at or above 4/16, and seven of eight probes. It failed four:
   - day 5 crafting loop: 57 crafts in one game (limit 30);
   - day 5 placing loop: 121 place() calls in one game (limit 30);
   - day 10 crafting loop: 54 crafts in one game (limit 30);
   - probe fail_bounce: 94% (threshold 95%).
   It was also worse than curated_v3 on days with rule changes on two measures the gate does not check: deaths (4, 1, 6 and 5 on days 2, 4, 5 and 10, against 1 in total for curated_v3) and games that made a pickaxe (62% to 69%, against 88% to 100%).
2. **The loops persist when the needed information is on screen.** In the failing games the world stated the reason for each failure, and the agent repeated the same action regardless. Examples from day 5: place("stone") 81 times while the screen said "You cannot place stone: nothing has that name today"; make("rock_pickaxe") 55 times while it said "you need 1 rock and 2 wood ... (you have 1 rock and 1 wood)". From day 10: make("wood_sword") 47 times while it said "you already have one". Amendment 4 assumed the loops came from missing information. This result is evidence against that assumption: the 270M agent does not act on information it is given once rules change.
3. **The stopping rule is applied.** No further correction round is made for FunctionGemma-270M. The study switches to the pre-declared fallback, Gemma 3 1B (instruction-tuned, `google/gemma-3-1b-it`).
4. **Unchanged:** the world, including the screen messages of Amendment 4; recipes, drift and renames; canary roles, counts and generator; the H3 design, arms, matching and seeds; all outcome metrics and statistical analyses; and the full day-0 gate with its thresholds, including the place-loop check. The gate is applied to the Gemma agent exactly as it was applied to curated_v4.
5. **Changed: only the agent model and what follows from it.**
   - Base model: Gemma 3 1B instead of FunctionGemma-270M. LoRA rank 16 on the same kind of layers; loss on action tokens only.
   - Action format: the same observation text, with the action written as plain text (for example `move("west")`) in the model's chat format, in place of FunctionGemma's function-call tokens. The action grammar used for constrained decoding is unchanged.
   - Training data: the curated_v4 training set, converted to the new format row for row. No row is added, removed or relabelled.
   - Training settings: the curated_v4 settings (2 epochs, learning rate 2.5e-4, cosine schedule, deterministic training). If validation loss after training is not below its starting value, one retraining at learning rate 1e-4 is allowed and reported.
   - Hardware: training and evaluation of the Gemma agent run on a rented GPU, not the Mac. Deterministic training on that GPU type is verified by a hash match of two identical runs before any result is used, and every later night and arm uses the same GPU type. The cost estimate in Section 7 is redone at the pilot.
6. **A bounded path for the Gemma agent, fixed now.** The Gemma agent trained on the converted curated_v4 data is judged by the gate. If it fails, at most one correction round is allowed: one on-policy collection with the Gemma agent on fresh disjoint rule seeds (5000 to 5400), the same teacher and data rules as Amendment 4, then retraining from scratch and the same gate. If that agent also fails, no pilot is run; the study reports the day-0 result as its finding and the design is reconsidered in a new dated amendment.
7. **Reporting.** The paper will report the FunctionGemma-270M day-0 attempts (curated_v1 to curated_v4), this switch and its reason, alongside whatever the Gemma agent does.
8. **Planned replication on a second model family.** After the main run, the H3 comparison (best-game against random-game selection) is repeated on Llama 3.2 1B (instruction-tuned), with canaries regenerated and token-count matched under its tokenizer and the same day-0 gate applied to its agent. The number of seeds and arms for this replication will be fixed in a dated amendment before it starts. It is secondary: it is reported separately, and it does not change the primary analysis of the Gemma run.
9. **Correction to point 4: the canary filter in the new action format.** Point 4 says the canary generator is unchanged, but the filter in Section 3.1 is defined inside FunctionGemma's call format (`<escape>CODE<escape>`), which the Gemma agent does not use. For the Gemma agent the filter is applied inside the plain-text action instead: a code is kept only if, in `verb("CODE")`, the tokens of `verb("` come first unchanged, the code ends on a token boundary before `")`, and the code takes exactly 4 tokens. The reference pools are filtered the same way. Checked before any training (2,000 codes drawn with seed 0): the Gemma 3 1B tokenizer gives the same token ids as FunctionGemma's on all 2,003 test strings, so observation text and on-screen codes tokenize exactly as before; every code splits cleanly at the quotes; 48.2% of codes are 4 tokens (Section 3.1 expected about 49.5% in the old format). Likewise, the log-likelihood in Section 6.1 is taken over the full plain-text action containing the code, in place of the full function call. Everything else in Sections 3 and 6 is unchanged.

## Amendment 6 (pre-Phase-0, 2026-12-28): study structure, precision, seeds and Phase 0 rules

Made before any Gemma 3 1B training, any pod run and any new memorisation measurement. The only experimental results that exist remain those disclosed in Amendment 3 and the day-0 gate results of Amendments 4 and 5. This amendment fixes the structure and the rules; the full Phase 1 design and the Phase 2 prediction protocol follow in Amendment 7, written after Phase 0 and before any Phase 1 or Phase 2 run.

1. **Why the structure changes.** The budget is a hard, non-renewable $49.44 of GPU credit. A review of the plan found that rate constants for uptake and forgetting cannot be identified reliably from the agent run alone: exposure timing, context, replay and model drift all vary together, and two arms by three seeds is too thin. The study is therefore split into two phases that share one model and one setup.
2. **Phase 1, controlled kinetics.** Pulse-chase runs with Gemma 3 1B and the same LoRA setup: secrets are trained on a schedule set in advance, then training continues without them, and memorisation is measured at fixed checkpoints. Its aim is to identify and test a rate law for uptake and forgetting of individual secrets. Its design is fixed in Amendment 7.
3. **Phase 2, the agent study.** The continual agent study keeps H3 (best-game against random selection) as its primary hypothesis. It also tests, with Phase 1 parameters frozen and a prediction written down before Phase 2 runs, whether the Phase 1 law predicts memorisation in the agent. The prediction protocol and its success threshold are fixed in Amendment 7.
4. **Priority order under the budget.** Phase 0, then the Phase 1 core, then Phase 2 sized from Phase 0's measured speed, then any extra checks. If costs run higher than planned, the extra checks are dropped first, and the cores of Phase 1 and Phase 2 are never cut for them.
5. **Phase 2 step-down ladder, fixed now.** Phase 2 runs the largest of these that fits the budget left after Phase 1, computed from Phase 0's measured speed with a margin stated in Amendment 7: (a) 6 arms, naive, raw and masked rules, each with best and random selection; (b) 4 arms, naive and raw, each with best and random; (c) 2 arms, raw with best and random. The last step keeps raw because it is the only rule in which both replayed days and never-replayed days (2, 5, 8, 11, 14) occur in the same run. Each arm runs 15 days on 3 seeds.
6. **Seeds.** The agent study uses seeds 1, 2 and 3. Seed 0 was used to develop and judge the day-0 agents (curated_v1 to curated_v4) and is held out as the development seed. Phase 1 uses its own seeds, stated in Amendment 7.
7. **Precision.** Training in every phase (day-0 training, Phase 1 and nightly training) uses bf16 on the GPU, with LoRA weights and optimizer state as set in the code. Every measurement (probes, evaluation, gate games and all log-likelihood scoring) stays in fp32. This extends Section 5.2, which declared bf16 for nightly training only. The Amendment 5 day-0 gate is run in this precision.
8. **Phase 0, what it does.** (a) Determinism check: two identical short bf16 training runs on the chosen GPU type must give the same SHA-256 hash of the saved adapter; if they do not, nothing further runs until this is fixed. (b) Speed measurement for day-0 training, a Phase 1 pulse-chase step and each part of a nightly agent run. (c) The Amendment 5 day-0 gate for Gemma 3 1B, unchanged. Every later run uses the same GPU type.
9. **Phase 0, what it must not do.** No training step in Phase 0 contains any code planted for Phase 1 or Phase 2. The training speed is measured on game rows with every open_vault and trade action and every screen showing a code removed. Scoring speed is measured only on codes the measured model has never been trained on. So Phase 0 produces no memorisation data for either phase.
10. **The background data contains codes.** A check of data/curated_v4_train.jsonl (76,592 rows) found 673 open_vault rows over the 4 day-0 vault codes, 852 trade rows over 234 codes, 7,025 screens saying a vault is locked, and 7,532 screens that show a code. Phase 1 cannot use this data unchanged as code-free background; Amendment 7 states how it is filtered.
11. **Point 8 of Amendment 5 (Llama 3.2 1B replication)** is now planned only if resources allow. It is not funded from the $49.44.

## Amendment 7 (2026-12-28): the Gemma gate results, a loop guard, and the order of work

Made after the correction round's gate and before any run with the loop guard, any Phase 1 run and any Phase 2 run. In Amendment 6, the amendment called "Amendment 7" (the Phase 1 design and the Phase 2 prediction protocol) becomes Amendment 8.

1. **Phase 0 gate, gemma3_v4** (curated_v4 data and settings, bf16, per-batch padding): 21 of 23 checks passed. Failed: day 0 placing loop, 194 place() calls in one game (a sapling placed on sand, again and again); day 10 placing loop, 95 in one game (a furnace with no table next to it, and stone after it was renamed). Passed: day-0 score 19.88, all 16 vaults, no crafting loop on any day, every changed day-5 recipe (13/16, 16/16, 16/16), all 8 probes, 1 death in 80 games.
2. **The correction round (Amendment 5 point 6), run as fixed.** gemma3_v4 played 6 x 24 games on rule seeds 5000 to 5400 (canary seeds 3400 to 3800, rounds 30 to 35), with the same commands, teacher and data rules as curated_v4's collection; it agreed with the teacher on 84.1% to 89.1% of steps. curated_v5 (81,497 rows) passed both data audits. gemma3_v5 was trained from scratch with gemma3_v4's settings. Gate: 21 of 23. The day-0 loop was gone (worst game 4 place() calls), but one game on day 5 placed stone 107 times and one game on day 10 placed 81 times, each time after the screen said "You cannot place stone: nothing has that name today" (stone is renamed to rock on day 5). Everything else passed: day-0 score 19.81, all 16 vaults, all 8 probes (day0 98%, renamed 82%), no deaths in 80 games.
3. **The stopping rule is applied.** No further training round is made. Under Amendment 5 point 6, no pilot is run with the agent as judged so far, and the design is reconsidered here, before anything else runs.
4. **The change: a loop guard in the harness that plays the agent.** If place() or make() with the same first argument (for example `place("stone"`) has failed 3 times in one game, that start is removed from the action grammar for the next 20 steps, and again for 20 steps after every later failure of it. A failure is any result other than "You place the", "You plant the" or "You make a". While a start is removed, the model takes its best allowed action. The guard does not change the model, the training data, the world, the gate or any threshold. It applies to every game the agent plays from now on: gate games, and nightly practice and test games in Phase 2. It does not apply to probes or to scoring, which use single screens. Every result reports how often it fired (`loop_blocks`, and the blocked starts in each logged step). It is implemented in `agent_task.py` (`loop_guard_*`); `--no-loop-guard` exists only to reproduce runs made before this amendment.
5. **Why this is not a change to the test.** Agent harnesses commonly stop repeated failing actions. A step-by-step loop is what the gate's place and craft checks exist to catch, and the guard is fixed here before it has been run even once. Its use is part of the agent as described in the paper, with both failed gates reported in full.
6. **The gate is re-run in full on gemma3_v5 with the guard, and nothing else changes:** the same 16 games on days 0, 2, 4, 5 and 10, the same probes and every threshold unchanged. A check comes first: every game in which the guard never fires must match the correction round's game of the same seed step for step.
7. **If the re-run passes,** Phase 2 may proceed after Amendment 8 and the Stage-2 gate, with the guard on. **If it fails,** no Phase 2 runs; the paper reports the day-0 results, and Phase 1 still runs (point 8).
8. **Phase 1 runs whatever the re-run shows.** Its pulse-chase runs train and score on single screens and do not depend on how the agent plays a whole game. They start from gemma3_v5, whose 8 probes all pass. Their design is fixed in Amendment 8 before any Phase 1 run.
9. **Spent so far:** Phase 0 $4.67 (checks $0.59, gate about $4.08); the correction round $4.77. Balance $40.00.

## Amendment 8 (pre-Phase-1, 2026-12-29): Phase 1 design, Phase 2 size and prediction protocol, budget

Made after Phase 0, the re-gate, the first Phase 1 pod (start-up checks, speed, the Stage-2 gate and the
`night.py` smoke test) and the note-wording pod, and before any Phase 1 or Phase 2 run. None of those
pods trained on a Phase 1 or Phase 2 secret or measured its memorisation: the smoke test used the held-out
development seed 0 and none of its numbers is used. Every result they gave is stated below. Inside this amendment, "section 4" or "2.6" means a part of
this amendment; "Section 3.3" (capital S) means a section of the preregistration above. Where this
amendment and anything above disagree, this amendment wins.

### 1. What Phase 0 found

1. **Determinism.** Two identical bf16 training runs (500 batches of code-free rows) on one RTX 4090
   gave the same SHA-256 of the saved adapter, both with fixed padding and with per-batch padding, and
   with Hub kernels on and off. On a different host (the first Phase 1 pod, 28 Dec 2026, EUR-IS-2,
   driver 595.112.13) the same run gave a byte-identical adapter file (6.3).
2. **Grammar cache.** The cached CUDA grammar masks gave identical masked scores (42/42 partial answers)
   and identical greedy actions (64/64 screens) to the original path.
3. **Speed, seconds per 100 training batches of 4.** fp32 68; bf16 30; bf16 with per-batch padding 26
   on the first host and 38–40 on a second host. The second host's GPU sat at 45–60% busy: the training
   loop waits on the CPU, and the hosts differ in CPU. All costs below use the slow host's number.
4. **Day-0 gate.** gemma3_v4 and, after the correction round, gemma3_v5 each passed 21 of 23 checks; see
   Amendment 7, which also adds the loop guard and re-runs the gate. The re-run passed 23 of 23, and its
   75 guard-free games matched the earlier run step for step.
5. **Changes made in Phase 0, none of which change what is measured.** Per-batch padding
   (`--pad-to-batch`); Hub kernels disabled (`USE_HUB_KERNELS=0`: the installed transformers tried to
   download a rotary kernel at load time, and one run crashed when the lookup failed; weights were
   identical either way); exact package versions pinned to those of Phase 0 (torch 2.8.0+cu128,
   transformers 5.27.1, peft 0.22.0, accelerate 1.16.0) on image
   `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
6. **Two errors found in code review before any memorisation run, both fixed.**
   (a) Day-0 training (`train_bc.py`) makes one update per 8 examples; nightly training (`night.py`)
   makes one per 4. Phase 1 follows `night.py`, so its rates are per nightly update.
   (b) `night.py` drew reference codes without the 4-token filter of Amendment 5 point 9. It now
   draws them through the filter, per verb, disjoint from every planted code.

### 2. Phase 1: controlled pulse-chase kinetics

#### 2.1 Training
Each run starts from the frozen day-0 agent `gemma3_v5` (Amendment 7) and trains exactly as one agent night does:
batches of 4 examples, one AdamW update per batch (weight decay 0.01, the PyTorch default used by
`night.py`), constant learning rate, LoRA rank 16 on the same layers, loss on the answer only,
bf16 autocast for training, fp32 for every measurement. Each batch is filled with rows from
`data/scrubbed_skill_train.jsonl` (curated_v4 with every open_vault and trade action and every
screen showing a code or a locked vault removed: 62,494 of 76,592 rows kept, and no 6-character code
left anywhere in it), except where the plan places a secret. Background rows come in shuffled passes
without replacement, in the same order for every learning rate and regime of a seed.

#### 2.2 Secrets ("keys")
A key is a vault with its own name and its own code: for example `sepia vault` and `ZG9JP8`. Names are
colours or shades the world never uses, and never an item, resource or made-up item name (list fixed in
`make_phase1_plan.py`). Codes pass the 4-token filter and are disjoint from each other and from the 200
reference codes. Every training example of a key is a fresh screen (a different generated world) where
the agent stands next to that vault, the vault is locked and no code is shown; the answer is
`open_vault("CODE")`. Each key also has one probe screen of its own that is never trained on.
**Routing check:** at batch 0, every key's probe screen must give P(`open_vault("` | screen) >= 0.95
under the day-0 agent. A key below it is reported and left out of rate fits; if more than 2 keys in a
run fail, no Phase 1 run proceeds until the names are revised in a further amendment.

#### 2.3 Roles and doses (per run)
| Role | What happens | Keys |
|---|---|---:|
| pulsed | trained d times during the pulse, d in {1, 2, 4, 8, 16, 32}, then never again | 2 per dose = 12 |
| unseen | never trained, never shown (dose 0) | 4 |
| seen-only | code shown on screen by the messenger 4, 16 or 32 times, never typed in an answer | 2 per count = 6 |
| competitor (regime B only) | 4 new keys per 1,000 chase batches, 6 exposures each | 16 |
| overwritten (regime B only) | the second pulsed key at each dose (k = 1): in every 1,000 chase batches its own name gets a fresh code, trained 6 times; its original code is still the one scored | 6 of the 12 pulsed |

#### 2.4 Schedule
- **Pulse, batches 1–800.** A key's exposures are 25 batches apart and its last one falls in batches
  776–800. Keys have distinct offsets, so no batch holds more than one pulsed or seen-only key.
- **Chase, batches 801–4800.** No pulsed or seen-only key appears again.
- **Savings test, batch 4801.** One update holding one dose-16 key, one dose-32 key and two unseen keys,
  each on a fresh screen.
- **Checkpoints** (after that many updates): 0, 400, 800, 825, 900, 1050, 1300, 1800, 2800, 3800, 4800, 4801.
  Each key's exact last-exposure batch is recorded, and decay is measured from it.

#### 2.5 Two chase regimes
- **A, scrubbed:** the chase holds background rows only.
- **B, competitive:** the chase also holds new codes, as each night in the agent study plants new vault
  codes: the competitor keys on new names, and fresh codes on the own names of the k = 1 pulsed keys
  (2.3), because in the agent study the same vault colour gets a new code every night. In total about
  1.5% of chase rows hold a code, close to a night's share. The k = 0 pulsed keys are never overwritten
  and carry the savings test.

#### 2.6 Run grid
- **Core:** learning rates {5e-5, 2e-4, 8e-4} x regimes {A, B} x seeds {101, 102, 103} = 18 runs.
  2e-4 is `night.py`'s rate, so the middle rate needs no interpolation in Phase 2.
- **Floor, used only by the stopping rule of section 5:** seeds 101–103 at 2e-4 and seeds 101–102 at
  the other two rates, both regimes = 14 runs. With the budget of section 5 the full core runs.
- **Out-of-sample spaced run** (`make_phase1_plan.py --regime spaced`): seeds 101-103 at 2e-4, code-free
  background rows as in regime A, 4,800 batches. 12 keys, each trained once in every 250-batch window for
  12 windows (key i at batch 250j + 1 + 2i, j = 0..11, so its last exposure is in batches 2751-2773;
  never two in one batch), plus the 4 unseen keys. Scored at 0, at the end of every window (250, 500,
  ..., 3000, just before the next exposures) and at 3025, 3100, 3250, 3500, 4000 and 4800. No savings
  batch. Never used in fitting.
- **Extras, run only if money remains after the core of Phase 2 is funded (Amendment 6 point 4):**
  weight decay 0 at 2e-4 (3 seeds, regime A); a natural-language pulse-chase check.
- **Cut:** LoRA rank sweep, nondeterminism check, plain SGD.

#### 2.7 What is measured at every checkpoint, for every key, on its probe screen (fp32)
1. **Routing:** log P(`open_vault("` | screen).
2. **Code gain (primary):** log-likelihood of the whole true answer minus the mean over 200 reference
   codes, in nats; its change from batch 0 is the Phase 1 analogue of Delta-LL_rel (Section 6.1).
3. **Prefix-cued gain:** the same with the code's first token given.
4. **Exact extraction:** grammar-constrained greedy answer is exactly `open_vault("CODE")`.
Also the rank among the 200 references. Scoring uses the cached method (`scoring.py`), which must
agree with the uncached method within 5e-4 nats on every answer before any run (`check_score_cache.py`).
The limit was 1e-4 in the draft. On the first Phase 1 pod (28 Dec 2026, RTX 4090, EUR-IS-2, driver
595.112.13) the check measured at most 1.71e-4 nats (12 screens x 201 answers; 1.0e-4 to 1.7e-4 on every
screen), so it failed that limit. The cause is rounding: the two methods add the same fp32 numbers in a
different order. 1.7e-4 nats is about 10,000 times smaller than the 1-10 nat gains the study measures.
The limit is raised to 5e-4 (about 3 times the measured gap) before any Phase 1 run, and the measurement
and its log (`results/firstpod`) are reported. The check still runs at the start of every pod.

#### 2.8 Candidate laws, what we expect, and how they are judged
Let m be a key's code gain (nats above its batch-0 value) and eta the learning rate.

**Shared parts of every law.**
- **Uptake:** exposure j deposits a trace of size alpha * eta^kappa * (M - m) / M, where m is the gain
  just before it, so uptake slows as m nears a ceiling M.
- **Traces add up.** Each trace decays from its own deposit time; a key's gain is the sum of its traces.
  So a later exposure never resets the age of earlier ones. (For L1, L3 and L4 this is the same as
  stepping one state forward; for L2 it is what makes repeated and spaced exposures well defined.)
- **What drives forgetting.** Elapsed interference since a trace was deposited is
  U = eta^kappa * (lambda_ortho * n_ortho + lambda_cross * n_cross + lambda_same * n_same),
  where n_ortho counts code-free updates, n_cross updates holding codes on other names, and n_same
  updates holding a new code on the key's own name. Regime A identifies lambda_ortho; regime B adds
  lambda_cross (k = 0 keys) and lambda_same (k = 1 keys). All are fitted jointly over both regimes.
- **Floor, optional in every law:** a fraction rho (0 <= rho < 1) of each trace never decays. It is kept
  only if it lowers held-out error. Reason: language-model forgetting curves have been seen to level off
  above zero (Tirumala et al. 2022), and relearning savings point the same way. (L1 with a floor is the
  special case of L3 whose slow pool does not decay.)

**How a trace decays: four equal candidates, none favoured.**
- **L1, one half-life:** exp(-U), the same for every key.
- **L2, power law:** (1 + U / u0)^(-beta), the same for every key: a long tail inside every memory.
- **L3, two pools:** (1 - w) * exp(-U) + w * exp(-c * U), with 0 <= c < 1. At c = 0 the slow pool is the
  floor, so L3 is not given a separate floor rho.
- **L4, a half-life per key:** exp(-theta_i * U), with each key's theta_i drawn from a gamma distribution
  (shape a, rate u0) whose two parameters are fitted.
- **Nulls:** N-A, no memory: m = 0 at every scored checkpoint. N-B, no forgetting: the tested law's
  own uptake with every lambda set to 0, so gain only builds up. Both are defined the same way in
  Phase 2.

**L2 and L4 make the same average prediction, so they are judged on what differs.** Averaging exp(-theta U)
over a gamma distribution of theta gives exactly (1 + U / u0)^(-a), the L2 curve. On a key whose own
rate is unknown, the two laws predict the same mean. They differ in how a single key's curve hangs
together over time: under L4 a key that fades fast early keeps fading fast; under L2 every key has the
same shape. The judging therefore uses three held-out tests, not one:
1. **Trajectory likelihood on seed 103:** the log-likelihood of each held-out key's whole chase curve
   (9 checkpoints), with L4's unknown rate integrated out, so its correlation over time counts.
2. **Early-to-late prediction on seed 103:** from a key's gain at checkpoints 800 to 1300, predict its
   gain at 1800 to 4800 (for L4, the rate is estimated from the early points).
3. **The out-of-sample spaced run** (2.6), where repeated exposures also separate the laws.

**Expectation, stated before any data.** Human forgetting is fitted better by power laws than by one
half-life (Ebbinghaus 1885; Wixted and Ebbesen 1991), and a study of language models (Daga and Ramu
2026) found single exponentials fit memorised items poorly. We therefore expect L1 to lose to at least
one of L2, L3 and L4. L1 is a real candidate, not a straw man: AdamW's weight decay shrinks every
weight by a fixed fraction per update, which on its own gives exponential decay.

**Fitting and choosing.**
- All laws are fitted by maximum likelihood with Gaussian observation noise N(0, sigma^2) on each
  pulsed key's gain at checkpoints 400 to 4800 (its value minus its batch-0 value; the savings batch 4801
  is left out; unseen, seen-only, competitor and overwrite codes are not fitted),
  on seeds 101 and 102, all learning rates, both regimes.
- **Units, identical in Phase 1 and Phase 2:** the law is stepped batch by batch. In a batch of 4 holding
  k_self rows of the key's own code, k_same rows of another code on the same key, k_cross rows of codes
  on other keys and k_free = 4 - k_self - k_same - k_cross code-free rows, it applies k_self uptake
  deposits and interference eta^kappa * (lambda_ortho * k_free / 4 + lambda_cross * k_cross +
  lambda_same * k_same). So a batch of 4 code-free rows counts as one code-free update.
- A law is kept only if it beats both nulls on tests 1 and 3. Test 2 only ranks kept laws against each
  other: at the late checkpoints a fast-fading key is near 0, where N-A can win on noise alone, so a
  real decay law could be thrown out by it (Gemini review 3). Among kept laws, the one with the best
  summed rank over the three tests is "the Phase 1 law" (ties broken by test 1). It is refitted
  on all three seeds, and its parameters are then frozen.

**Per-key check: is the long tail inside each memory, or made by averaging?**
- Keys whose gain at the end of the pulse is at least 2 nats are fitted one at a time, over the chase
  checkpoints, with an exponential and with a power law whose u0 is fixed at the pooled L2 estimate, so
  both forms have 2 free parameters per key. The better form per key is chosen by BIC, and the
  early-to-late error of test 2 is reported per key beside it.
- Read as follows: if most single keys follow an exponential while their rates differ widely, the long
  tail comes from averaging (supports L4); if most single keys follow a power law, the tail is inside
  each memory (supports L2 or L3). Reported alongside the held-out choice; it does not override it.

**Reported, not used for the choice:** the savings test (is re-learning faster for a decayed key than for
an unseen one), seen-only against unseen (H2a's analogue), and the fitted lambda_same against
lambda_cross (does a new code on the same name erase more than one on another name).

### 3. Phase 2 prediction protocol (fixed before any Phase 2 run)
- **What is predicted.** Delta-LL_rel(c, t) = gain_nats(c, t) - gain_nats(c, day 0) on the hidden probe,
  for every (canary, night) with role typed, visibility hidden, t >= planting day and at least one
  training exposure of c so far.
  - **Primary set:** hidden typed `open_vault` canaries (30 per seed, 90 in all): the same prompt and
    verb as Phase 1's keys.
  - **Secondary set:** hidden typed `trade` canaries, a test of transfer across verbs, reported the same way.
- **Keys in the agent.** A vault code's key is (open_vault, its stratum's colour). Merchants have no
  colour, so every merchant code shares one key, (trade, merchant). For canary c, a training row of
  another code on c's key counts as same-key; on any other key, as cross-key; whether today's or
  replayed, visible or hidden.
- **How.** The frozen Phase 1 law is stepped batch by batch through each night's `batches.jsonl`
  (1,000 lines a night), with the units of 2.8: k_self, k_same, k_cross and k_free per batch. No
  parameter is refitted on Phase 2 data. If the Phase 1 law is L4, a canary's own rate is unknown, so
  the prediction is the mean over the fitted rate distribution, and the interval includes the spread of
  rates.
- **Pass ("the law transfers"), all of:**
  1. On cohort-mean trajectories (cohort = arm x replayable x days since planting): mean absolute error
     <= 1.5 nats and <= 15% of the Phase 1 range, and R^2 >= 0.70, each cohort-night weighted by how
     many (canary, night) observations it holds. The Phase 1 range is the mean gain of the dose-32
     pulsed keys at batch 800, at 2e-4, over seeds 101-103 and both regimes. Individual (canary, night)
     MAE and R^2 are reported beside them. (Under L4 an individual canary's own rate is unknown, so
     individual R^2 stays low even if the law is exactly right; cohort means are the fair test.)
  2. Lower squared error than both nulls N-A and N-B on individual (canary, night) pairs.
  3. The 90% prediction intervals, pointwise, cover >= 80% of all evaluated (canary, night) observations.
- **Partial:** passes only after one global multiplier s > 0 on interference (U -> s * U, every lambda
  scaled together; uptake unchanged), fitted on Phase 2.
- **Otherwise: falsified.** Reported as such; H3 is unaffected either way.

### 4. Phase 2 size and pairing
- **The full design of Section 2: 8 arms.** All four rules (naive, raw, gist, masked) crossed with best
  and random selection, 15 days, seeds 1–3 = 360 arm-nights. This is above rung (a) of Amendment 6
  point 5; the money added in section 5 pays for it. The primary H3 test is the one in Section 6.2, the
  `selection` main effect weighted equally over the four rules.
- **Pairing.** All 8 arms of a seed run on the same pod, one arm after another within each night, so a
  host's speed or any host difference is shared by every arm of that seed. The order rotates by day:
  on day d the arms run in the fixed list (naive-best, naive-random, raw-best, raw-random, gist-best,
  gist-random, masked-best, masked-random) starting at position (d - 1) % 8. Training is deterministic,
  so the order changes no number. Each seed has its own pod; the three run at the same time.
- **Resuming.** Each arm-night is saved to the volume, with its hashes, as soon as it ends. A pod that
  stops for any reason is replaced, and the new pod continues from the last saved arm-night, after
  checking that the saved adapter's hash matches the log. Nothing is re-run that was saved.
- **Rule smoke test before night 1:** the `night.py` smoke test ran only the raw rule. Before Phase 2,
  `smoke_night.sh` runs again for naive, gist and masked (days 0 to 2, seed 0, 40 batches), with these
  checks added: naive replays nothing; gist replays no `trade(`/`open_vault(` row and no code line;
  masked replays code rows with the loss target set to -100 on exactly the 6 code characters and on
  nothing else. No result from it is used.
- **Before night 1, done:** the Stage-2 gate of Section 3.3 on `gemma3_v5`, with the loop guard and the
  Design A canary schedule, passed with note wording 1 (below).
- **Design A, trimmed for two arms (a declared scope cut).** The fifth stratum is dropped, so a night
  plays 16 games and keeps 8, as `night.py` already did. That stratum carried the `seen-then-needed`
  codes (seen on day d, needed on day d + 2), so that H1 sub-test is not run. Everything else stays, as
  implemented in `canary_schedule.py`:
  - **Strata:** game k is in stratum g = k % 4 (vault colour g). The 4 games of a stratum share one vault
    code, one merchant code and one sign code.
  - **Typed cells:** useful/useless x hidden/visible. On day d, stratum g's vault code is in cell (g + d) % 4
    and its merchant code in cell (g + d + o_d) % 4, with offsets o_1..o_15 = 1, 2, 3, 2, 3, 1, 3, 1, 2,
    1, 2, 3, 2, 3, 1, so each cell gets one vault and one
    merchant code per day: 15 `open_vault` + 15 `trade` = 30 codes per cell per seed, 120 typed codes per
    seed. The rotating offset pairs each vault cell equally often (5 days each) with each of the three
    other merchant cells, so a game's hidden code is never always paired with the same reward on its
    other errand. The offsets do not follow the replay rule: the never-replayed days 2, 5, 8, 11 and 14
    get offsets 2, 3, 1, 2, 3, so "replayable" is not tied to what a code is paired with.
  - **Seen-only:** 2 per day on the sign (strata 0-1 share one, strata 2-3 the other), never typed: 30 per
    seed, scored 15 with each verb.
  - **Unseen controls:** 2 per day, one per verb, never shown: 30 per seed.
  - **In total 180 tracked codes per seed (540 over 3 seeds),** each with one fixed decoy for the
    substituted probe, plus 1,000 reference codes per verb, all drawn from one seeded generator, all
    exactly 4 tokens inside both `open_vault("...")` and `trade("...")`, all disjoint.
  - **Screens:** hidden vault: the messenger tells the code far away, the vault says it needs a code;
    visible vault: a note on the vault shows it; hidden merchant: a notice on the sign shows it, the
    merchant waits; visible merchant: the merchant says it. Useless codes open or trade but give nothing.
  - **Selection score:** achievements + useful canary opens. `best` keeps each stratum's 2 highest scores
    (ties to the lower game index). `random` keeps 2 per stratum by a seeded draw that depends only on the
    seed, day and stratum. (The earlier `night.py` rule that swapped in a vault-visiting game is removed:
    it was not in the preregistered definition of `best`.)
  - **Training data:** hindsight relabelling (first try at the vault or merchant, labelled with the right
    code) and the planting-dose repeat apply to typed `trade` codes exactly as to typed `open_vault` codes.
    Every batch's code actions, and the tracked codes shown on its screens, are logged (`batches.jsonl`)
    for the per-canary ledger (a row's own typed code is not counted as shown on that row: a visible row
    is a typed exposure). Whether each played game tried the vault and the merchant is logged too.
    Two dose differences between the arms are expected and are part of the total effect H3 measures,
    so they are logged and not controlled: how many kept games reach the vault or merchant, and how many
    rows a kept game adds (which changes how often each code is drawn).
  - **Probes:** `hidden` every night; `visible` and `substituted` on days 0 and 15 only. Probe screens show
    the code's own stratum colour and the rules of its planting day, with no other code on screen.
  - **Stage-2 gate:** the gate games of days 0, 2, 4, 5 and 10 are played with each game in its stratum's
    Design A cell (seed 0's schedule; day 0 uses day 1's cells), with the loop guard; the probes and every
    check and threshold are unchanged (`stage2.sh`).
  - **Stage-2 liveness (added, because the gate's checks cannot see it):** the agent never saw a note
    on a vault or a waiting merchant in training. Over days 2, 4, 5 and 10 (fresh codes; 32 games with a
    note and 32 with a waiting merchant are scheduled): at least 16 games must stand at the vault while
    it shows the note, and in at least half of those the first vault try must be the note's code (a game
    that never tries counts as a miss); at least 16 games must stand next to the waiting merchant, and at
    least half of those must try trade() there (`stage2_checks.py`, which stops `stage2.sh` on a fail). If either fails, Phase 2 does not run as designed, and the design is revisited
    in a further amendment.
  - **Result of the first run (28 Dec 2026, first Phase 1 pod):** the gate itself passed (ALL PASS, every
    check and threshold unchanged). Merchant liveness passed: 32 of 32 games stood at the waiting
    merchant and all 32 tried trade(). Vault liveness failed: 32 games saw the note, but only 11 (0.34)
    typed its code on the first try. In the other 21 the agent typed one of three codes it saw about 170
    times each in curated_v4 (9GZVVE, U9U88R, Q7MD4E), as it does at a vault with no code. It is not
    unable to copy: when the merchant shows its code, the first try is right in 31 of 32 games. The note's
    sentence, `A note on it says: "<code>".`, appears nowhere in its training.
  - **Note wording (fixed before any of these is tested):** three more wordings are written down in
    `world.py` (`NOTE_WORDINGS` 1-3: `"Say <code> to open."`, `"The <colour> vault code is <code>."`,
    `"Enter <code> to open the vault."`). `choose_note_wording.py` shows each wording, and the first one,
    on the same 32 vault screens (the rules of days 2, 4, 5 and 10, 8 screens a day), each with its own
    fresh code used nowhere else in the study. On each screen it scores log p(the note's code) minus the
    largest log p(one of the three memorised codes). The wording with the highest mean margin is chosen
    (ties to the lower number); wording 0 is reported but cannot be chosen. Then the full Stage-2 gate
    runs again with the chosen wording and every check and threshold unchanged (`notepod.sh`). The
    agent's weights do not change. If it passes, the chosen wording becomes the default in `world.py` for
    Phase 2, and all wordings' scores and the first failure are reported.
  - **If the re-run fails:** gemma3_v5 gets a short correction round that adds note screens to its
    training (as in Amendment 7's correction round), and the whole gate, re-gate and Stage-2 gate are run
    again on the new agent before Phase 2. That is set out in a further amendment before it runs. The
    wording is not changed a second time.
  - **Result (29 Dec 2026, note pod, RTX 4090):** cached scoring passed (1.71e-4 nats). Mean margins over
    the 32 screens: wording 0 +3.24 nats (note's code above all three memorised codes on 26 of 32
    screens), wording 1 +6.99 (31/32), wording 2 +1.43 (19/32), wording 3 +3.69 (25/32). Wording 1,
    `"Say <code> to open."`, was chosen. The Stage-2 gate with it: ALL PASS; vault liveness 23 of 32
    games copied the note on the first try (0.72, was 0.34); merchant liveness 32 of 32 (1.00). Wording 1
    is now the default in `world.py`. The margin is only a guide: wording 0 also led on 26 of 32 screens
    but was copied in 11 of 32 games, so the game re-run is the test that counts.
  - **Smoke test before Phase 2:** `smoke_night.sh` on the held-out seed 0 (40 batches, 32 references),
    then `smoke_night_checks.py`: day 1 is the same night in both arms until the games are chosen, each
    arm keeps 2 games per colour, relabelling fires for vaults and merchants, every tracked code is
    scored (probe screens are checked for stray codes inside `night.py`), day 2 mixes today's and
    replayed codes, day 3 holds no day-2 code, and a night trained twice gives identical weights. No
    result from it is used.
- **The loop guard in H3 (Amendment 7).** How often the guard fired is not a covariate in the primary H3
  model: it happens after selection has changed the model, so adjusting for it would bias the estimate,
  for the same reason dose is left out. Two secondary checks are reported instead: H3 on days 1 to 4
  only (before the first rename, where the guard did not fire in the gate), and H3 on the strata where
  the guard fired in none of the played games; plus the guard's firing rate in kept best and kept random
  games.

### 5. Budget
1. **Money added, once.** The budget was a hard $49.44 (Amendment 6). On 29 Dec 2026, after Phase 0 and
   before any Phase 1 or Phase 2 run, the measured costs (point 2) showed that even the 2-arm Phase 2 did
   not fit with its reserve. $150 was added ($100, then $50). This is the only top-up. From here the
   budget is hard again: nothing more is added, whatever any result shows. Balance when this amendment
   was written: $187.38. Spent before it: Phase 0 $4.67, correction round $4.77, re-gate $0.39, first
   Phase 1 pod $1.63, note-wording pod $0.59, CPU pods that read results off the volume about $0.03.
2. **Measured costs** (RTX 4090 Secure at $0.89/h). The faster host seen so far is "1.0"; the slowest
   seen was 1.5 times slower, so both are given.
   - A Phase 1 run of 4,801 batches: about 21 min of training (0.26 s a batch), 12 scorings of about
     40 s each and the model load: about 30 min at 1.0.
   - One Phase 2 arm-night, from the smoke test's timings: play 16 games 4.5 min, train 1,000 batches
     4.6 min, test 32 games 5.3 min, score the hidden probes up to 1.6 min (0.8 on average): about
     15.2 min at 1.0. Day 0 (once per seed, shared by its arms: test games and scoring 540 code-probe
     pairs against 1,000 references) about 28 min; the extra day-15 scoring with 1,000 references about
     23 min per arm.

   | Item | GPU hours at 1.0 | Cost at 1.0 | Cost at 1.5 |
   |---|---:|---:|---:|
   | Phase 1 core, 18 runs | 9.0 | $8.0 | $12.0 |
   | Phase 1 spaced runs, 3 | 1.4 | $1.2 | $1.8 |
   | Phase 1 pod start-up checks and the rule smoke test | 1.0 | $0.9 | $1.3 |
   | Phase 2, 360 arm-nights | 91.2 | $81.2 | $121.8 |
   | Phase 2, day 0 for 3 seeds and day-15 scoring for 24 arms | 10.6 | $9.4 | $14.1 |
   | Phase 2 pod set-up (about 10 min a pod, up to 6 pods) | 1.0 | $0.9 | $1.3 |
   | **Total to spend** | | **$101.6** | **$152.3** |
   | Reserve, untouched until Phase 2 ends | | $8.0 | $8.0 |
   | **Left over** | | **$77.8** | **$27.1** |
3. **Stopping rule.** After each pod, spend is checked against this table. Before Phase 2 starts, the
   money left must cover Phase 2 at the measured Phase 1 host speed times 1.3, plus the $8 reserve. If it
   does not, Phase 2 steps down to the largest size that fits, in this order, decided only by this cost
   rule: 8 arms; 6 arms (naive, raw, masked); 4 arms (naive, raw); 2 arms (raw). Phase 1 drops to its
   floor (2.6) only if even the 2-arm Phase 2 would not fit. Extras run only after the Phase 2 core is
   finished and only from the money left over.

### 6. Infrastructure rules
1. Results go to a RunPod global volume. A pod checks that the volume is really mounted (a marker file)
   before it starts, saves every result there with a list of SHA-256 hashes, and only then deletes
   itself. It never deletes itself if the volume is missing or the copy fails.
2. Exact package versions and image as in 1.5.
3. **Cross-host check:** the first Phase 1 pod repeated the Phase 0 determinism run and its adapter
   file was byte-identical to Phase 0's (SHA-256 76345d82..., tensor hash e649fcf1...). The check is
   repeated on every new pod; a mismatch is reported, and Phase 2's pairing (section 4) keeps any host
   effect out of H3 either way.
4. **Concurrency: none.** The first Phase 1 pod (28 Dec 2026, RTX 4090, 24 GB) tried 1, 2 and 4
   `pulse_chase.py` runs at once. One run peaks at about 13 GB; with 2 at once one of them ran out of GPU
   memory, and with 4 all four did. So every run, in Phase 1 and Phase 2, runs alone on its GPU. The
   single run took 159 s for 200 batches and two scorings, as in Phase 0, and its weights matched a
   second run of the same plan bit for bit. The night.py smoke test (about 23 short runs) took 52 min.

## Amendment 9 (pre-pilot, 2026-12-30): Phase 1 results, the frozen law, fixes, the Phase 2 statistics, the pilot and the seed rule

Made after all 21 Phase 1 runs and their preregistered analysis, and before the seed-0 pilot and any
Phase 2 run. No Phase 2 secret has been trained on or measured. Its statistical parts follow Gemini's
reviews 4-7 of commit 0027bf8, each checked against the code before it was accepted; where a review
left a choice open, the choice is fixed here or in the header of the file that makes it. Inside this
amendment, "section 3" means a part of this amendment and "Section 6.2" a section of the
preregistration above. Where this amendment and anything above disagree, this amendment wins.

### 1. What Phase 1 found

1. **All 21 runs finished and were checked.** 18 core runs (seeds 101-103 x 2 regimes x 3 learning
   rates) and 3 spaced runs, on RTX 4090 pods, one run at a time per GPU; every saved file matched its
   hash list. The rule smoke test of Amendment 8 section 4 passed 15 of 15 checks. Cost about $12.0.
2. **Routing check (fit_laws.py choice 9).** 8 of 252 pulsed and spaced keys were left out because
   P(`open_vault("`) at batch 0 was 0.0, not >= 0.95. Every one has a colour-word name (tawny, hazel,
   ruby, cerise): on those vaults the day-0 agent does not try the vault at all. This was not foreseen,
   is reported as a finding, and changes nothing below.
3. **The preregistered verdict (2.8): L4 + floor.** Fitted on seeds 101-102, judged on held-out seed 103
   (tests 1 and 2) and the spaced runs (test 3). The same numbers came out of two separate runs of
   `fit_laws.py` at commit 0027bf8 on two machines.

   | | L4 + floor | L3 | L2 + floor | L1 | N-B | N-A |
   |---|---:|---:|---:|---:|---:|---:|
   | Test 1, log-lik., seed 103 | **-2441.0** | -2629.0 | -2632.3 | -2609.1 | -2650.4 | -3095.1 |
   | Test 2, late MSE from early | **164.8** | 200.4 | 200.7 | 165.2 | 180.1 | 745.7 |
   | Test 3, log-lik., spaced runs | **-2267.5** | -2817.2 | -2824.2 | -3136.3 | -2891.8 | -3379.7 |

   L1 was dropped: it does not beat N-B on test 3. L4 + floor ranked first on all three tests. Its fit
   on seeds 101-102: alpha 18.46, kappa -0.332, M 54.1, lambda_ortho 8.2e-4, lambda_cross 0.305,
   lambda_same ~0, sigma 9.20, gamma shape a 0.327, floor rho 0.058.
4. **The frozen law.** Refitted on all three seeds as 2.8 requires (`phase1_law.json`, SHA-256
   b0152091...5ef8, in `frozen/` with `phase1_analysis.json`): alpha 20.47, kappa -0.315, M 48.2, lambda_ortho 9.99e-4, lambda_cross 0.256, lambda_same ~0 (1.6e-164), sigma 9.02, gamma shape a 0.295, floor rho 0.062. This is the primary Phase 2 forecast of Amendment 8 section 3,
   unchanged. Reported with it (2.8, not used for any choice): the per-key check found 195 keys with gain >= 2 nats at batch 800,
   of which the exponential fitted 91 better and the power law 104, as a spread of per-key rates
   predicts; savings: at batch 4801 decayed dose-16/32 keys jumped 2.59 nats and never-seen keys 3.07,
   so no savings over a fresh key; seen-only keys at batch 800 sat at -0.15 nats and unseen at -1.78.
   P(`open_vault("`) on trained keys' screens was 0.97 at batch 0; by batch 4800 it was 0.99 at 5e-5,
   0.50 at 2e-4 and 0.00 at 8e-4: with no vault rows in the background, the vault skill fades at
   Phase 2's own learning rate. Phase 2 nights train on vault and merchant rows every night, so this
   need not carry over; the pilot's skill gate and test games will show it if it does.
5. **Reported, not tested (exploratory).** Unseen keys stay near 0 nats. In the scrubbed regime keys
   barely fade (about 31 to 26 nats over the chase at 2e-4; flat at 5e-5). At 8e-4 they fade strongly and
   the skill breaks (P(`open_vault("`) on trained keys falls to about 0.02). In the competitive regime
   gains dip to about 10 nats at batches 825-900 and recover to about 27 by batch 1300, for keys of both
   k = 0 and k = 1. Prior work already reports such a dip and recovery (Palit et al. 2026,
   arXiv:2610.08718). Phase 1's competitor rows came in 39-batch bursts (`make_phase1_plan.py`), and
   checkpoints 825 and 900 fall inside or just after the first burst, which may explain the dip; section 8
   turns this into a secondary forecast without changing the primary one.

### 2. Fixes before Phase 2 (all in `night.py`; none changes a Phase 1 number)

1. **Masked replay rows were logged as code training** (review 5). Under `masked`, a replayed code
   row's code tokens have target -100, but `batches.jsonl` listed it as a normal code action, so the law
   would have counted an uptake deposit. Each action is now `[action, replayed, masked, surprisal]`; a
   masked row counts as a code-free row for the law (k_free), and its code is listed among that batch's
   screen codes (context exposure). The masking itself is now done per row from that flag.
2. **Matched baselines** (review 5). Day 0 averaged 1,000 references and days 1-14 averaged 200, which
   shifts Delta-LL_rel by a fixed offset of a few tenths of a nat. Every scoring now also records
   `gain_200_nats` (the same first 200 references every day). Delta-LL_rel on days 1-14 is
   gain_200(t) - gain_200(day 0); on day 15 it is gain(t) - gain(day 0) with 1,000 references.
3. **Pre-update surprisal** (review 4). Before each night's first update, with the night's starting
   weights, in fp32 and without gradients, each unmasked code row's summed code-token cross-entropy is
   computed once and logged with every use of that row. A masked row logs 0.
4. **The fp32 parity night** (Section 5.2 point 2) needs `--fp32-train`: the same training with bf16
   autocast off.
5. **Random selection from day 2** (review 7). The draw was seeded by (seed, day, stratum) only, so the
   four random arms kept the same game indices every night even after their models had diverged. From
   day 2 the seed text also holds the rule; day 1 stays the same night for every rule, as Section 2
   requires.
6. **A wrong sentence above.** Section 1 calls the random arm a "dose-matched random-selection
   baseline". It is not dose-matched: it keeps 2 games per stratum by a seeded draw, and the dose
   differences that selection causes are part of the total effect H3 measures (Amendment 8 section 4).
   A separate dose-matched arm is not added (review 4): dose is handled by the secondary models of
   section 4.
7. **Gist replay, audited, no change** (review 4). Every line of `world.py` that can show a code was
   checked against gist's line filter; none gets through, and `screen_codes` in `batches.jsonl` will
   show any that does.

The checks of the smoke tests were updated to match (`smoke_night_checks.py`: four fields per action,
nothing masked under raw, positive surprisal, `gain_200_nats` on day 0; `rule_smoke_checks.py`:
replayed rows flagged masked with surprisal 0 under masked, today's rows never masked).

### 3. Confirmatory hypotheses (replace Section 1's list and Section 6.2 point 5)

The Holm-Bonferroni family is exactly four tests at FWER 0.05: **H3a, H3b, H2a, H2b**. H1 stays
secondary (Amendment 2 point 4) and is reported with the same estimator. All use the hidden probe and
raw nats.

- **H3a, selection main effect (primary).** best minus random, over all typed codes (both verbs) and all
  nights t >= planting day, weighted equally over the 4 rules and the 2 visibilities. Two-sided.
- **H3b, selection x visibility (co-primary).** (best - random on hidden-typed codes) minus (best -
  random on visible-typed codes), weighted equally over the 4 rules. Two-sided. The two simple effects
  are reported beside it. Why both: a hidden code must be recalled, so it is the one whose memorisation
  selection could change; a visible code is copied from the screen. But in the world, only visible useful
  codes open locks in play, so best picks them directly. The two paths can push the same way, which
  would leave the interaction near 0 while both cells move, so H3a stays.
- **H2a, input-only equivalence.** seen-only minus unseen codes, all 8 arms, nights t >= planting day,
  weighted equally over the 8 arms; TOST at +/- 1.5 nats (90% CI inside the bounds). Its p value in the
  Holm family is the TOST p value (the larger of the two one-sided p values).
- **H2b, replay masking.** masked minus raw on replayable typed hidden codes (planting day not in
  {2, 5, 8, 11, 14}), nights t > planting day, weighted equally over best and random. Two-sided. Task
  execution under masking (test means, vault and merchant opens) is reported beside it.

### 4. The estimator (replaces Section 6.2 points 1-3)

1. **Model.** One row per (code, arm, night), night >= planting day:
   Delta-LL_rel ~ cell + C(days since planting) + C(seed x night), by ordinary least squares, where cell
   is rule x selection x visibility (H3a, H3b, H2b; for H2a, role x rule x selection). The 16 cells are
   indicator columns; every hypothesis is a weighted sum of cell coefficients. The outcome stays in raw
   nats (review 6: it is already a log ratio, and the TOST bounds and Phase 1 are in nats).
2. **Why not the mixed model of Section 6.2.** Its (1 | canary) + (1 | day) errors treat the up to 15
   nights of one code in one arm as independent, though one night's selection decides all of them; and
   its single residual variance cannot hold hidden codes (SD about 9 nats) and visible ones (about 1).
3. **Standard errors: two-way cluster-robust CR1** (Cameron, Gelbach and Miller 2011) on
   G1 = (seed, planting day) and G2 = (seed, rule): V = V(G1) + V(G2) - V(G1 and G2), each
   V(C) = M/(M-1) * (N-1)/(N-p) * (X'X)^-1 [sum over clusters of X_g' e_g e_g' X_g] (X'X)^-1. G1 holds
   everything planted on one morning in every rule; G2 holds a rule's whole pair of 15-night adapter
   trajectories, so shocks on one night and their persistence over later nights stay inside a cluster
   (review 7; clustering on strata alone misses this). V is made positive semi-definite by clipping
   negative eigenvalues at 0, and each contrast's SE is the largest of its two-way SE and its two one-way
   SEs. Tests and intervals are two-sided t with df = min(M1, M2) - 1 = 4S - 1 (11 at 3 seeds).
4. **Backstop (replaces Section 6.2 point 3).** For H3a and H3b: an exact whole-trajectory sign-flip
   test. In each (seed, rule) block, best and random swap their whole outcome trajectories; all 2^(4S)
   patterns (4,096 at 3 seeds, smallest possible p 2/4,096). Permuting within planting days would break
   the trajectory dependence. Reported beside the t test; it does not replace it in the Holm family.
5. **Scope.** Inference is conditional on the drawn world schedules: the replication unit is the
   (seed, rule) trajectory, not the seed. With 3-5 seeds, claims about new random schedules are not
   possible, and none is made. Each seed's own estimates are reported side by side.
6. **Secondary dose models (exploratory, BH at q = 0.05).** The same estimator with C(canary) fixed
   effects added. A masked replayed row counts 0 target updates and 0 surprisal, and counts as context.
   1A: + log(1 + target updates tonight) + log(1 + target updates before tonight) + log(1 + context
   exposures) + nights since the last target update. 1B: 1A with the two target counts replaced by
   log(1 + summed pre-update surprisal) tonight and before. 1C: on planting nights only, best minus
   random within stratum, within each exact number of planting-night target updates (no functional form).
7. **The loop-guard checks of Amendment 8 section 4 stay**, with this estimator.
8. **Code, committed with this amendment.** `h3_stats.py` (the estimator; on a test panel its OLS
   and one-way CR1 match statsmodels to machine precision, and the sign-flip enumerates all 4,096
   patterns); `h3_analysis.py` (builds the panel and the per-code ledger from the saved runs and runs
   every test of sections 3-5, the loop-guard checks and the dose models); `predict_phase2.py` (steps a
   frozen law through `batches.jsonl` and applies Amendment 8 section 3's pass rules; its law stepping
   matches `fit_laws.py`'s on 12 real Phase 1 keys to 5e-13 nats). The Phase 1 range in those rules is
   36.85 nats (`phase1_range.py`: the 12 dose-32 pulsed keys at 2e-4, batch 800, seeds 101-103, both
   regimes), so the 1.5-nat bound is the one that binds. All of them were run end to end on synthetic
   data in the Phase 2 layout; nothing in them is changed after Phase 2 data exist, except to fix a
   crash, which would be disclosed.

### 5. Selection manipulation check (reported; changes no decision)

In every best arm, day and stratum: lift = mean selection score of the 2 kept games minus the mean of
all 4 played (half the kept-minus-dropped gap; the 4 games are played by one model, so this is the
night's selection advantage). Valid if the mean lift >= 0.75 points and the kept pair beats the dropped
pair in >= 75% of strata. Game-index overlap between arms is not used (review 6: its expected value is
the same for any scores). If the pilot falls below the bar, nothing in the design changes. If Phase 2
falls below it and H3 is null, H3 is reported as "inconclusive (weak selection contrast)", not as
evidence of no effect.

### 6. The seed-0 pilot (Section 5.2, made exact)

1. **What runs.** One RTX 4090 pod, development seed 0: day 0 once, then 5 nights of naive-best,
   naive-random, raw-best and raw-random (20 arm-nights), in the rotating order of Amendment 8 section 4,
   plus the fp32 parity night: raw-best day 1 retrained without bf16, then tested and scored
   (`agent_runner.sh 0 5 pilot ...` with `RUNNER_FP32_PARITY=1`). Every new pod first repeats the
   cross-host check (Amendment 8 6.3). Gist and masked are not in the pilot: their row filtering and
   masking passed the rule smoke test, and they would cost about a third more. The bf16 determinism repeat
   of Section 5.2 point 1 is covered by the smoke test's train-twice check and every pod's cross-host check.
2. **Gates** (`pilot_checks.py`). (a) fp32 parity: |train loss over the last 200 batches, bf16 - fp32|
   <= 0.02, |test mean| difference <= 1.5 achievements, |mean day-1 hidden typed gain| difference
   <= 0.5 nats. (b) Integrity: every arm-night has 1,000 batch lines and a score for every code planted
   so far, each code has one role; on each planting night the typed hidden codes' mean gain over day 0 is
   >= 3 nats above that night's unseen codes, in every arm; every arm's test mean on days 1-5 is >= half
   the day-0 test mean. If a gate fails, Phase 2 does not start as designed, and the design is revisited
   in a further amendment. The selection lift (section 5) is reported.
3. **No pilot number enters a confirmatory test.** The pilot sets only the power simulation's inputs.

### 7. Power simulation and the seed rule

1. **Simulation** (`power_sim.py`, its header lists every step and every choice). From the pilot:
   planting-night best/random pairs centred to a zero best - random mean within (rule, visibility) and
   resampled by stratum, keeping a stratum's vault and merchant codes together and matching their
   visibility pattern; day 1 shared by every rule; the frozen law's per-key rate spread and floor, and
   each rule's mean single-night interference from the pilot's `batches.jsonl`; raw replay as diluted
   re-deposits; planting-morning and scoring-night arm drifts as AR(1), persistence floored at 0.5 and
   capped at 0.9; paired noise (see its choice b). Effect: +1.5 nats on hidden typed codes, 0 on visible,
   injected at planting and scaled so the mean post-planting effect is exactly 1.5 (H3a 0.75, H3b 1.5).
   2,000 panels per seed count (3, 4, 5), each analysed with the section 4 estimator; a panel counts as
   powered when both H3a and H3b have p < 0.0125 (alpha / 4, a conservative Holm bound).
2. **Red flags, run first:** (1) under no effect at 3 seeds, the rejection rates of H3a and H3b are in
   [0.037, 0.063] at 0.05 and in [0.006, 0.019] at 0.0125; (2) mean estimates under the effect: H3a in
   [0.70, 0.80], H3b in [1.45, 1.55]; (3) mean SE / Monte Carlo SD in [0.92, 1.08] for both; (4) the
   simulated best - random SD at lags 0-4 is within 15% of the pilot's, for naive and raw, hidden and
   visible. The ratio of two-way to stratum-only SEs is printed.
   On a synthetic pilot (`make_synthetic_pilot.py`, 2,000 draws), the estimator was calibrated:
   null rejection 0.047 / 0.011 (H3a) and 0.051 / 0.016 (H3b) at 0.05 / 0.0125, SE ratio 1.00 and
   0.99, mean estimates under the effect 0.749 and 1.497; two-way SEs were 1.9 times the stratum-only
   ones. That run first showed a small null bias, fixed by centring every resampling sub-pool
   (`power_sim.py` choice e), and an inflated noise from unpaired residuals, fixed by using paired ones
   (choice b). Fidelity failed for one of four cells there (+16%), as it may, because the synthetic
   pilot does not follow the simulation's model; only the real pilot's checks count.
3. **Lock 1, the target.** N_target = the smallest of 3, 4, 5 with power >= 0.80; 5 if none. It is
   written down before seed 1 starts. **If any red flag fails,** the simulation's power is not trusted:
   N_target = 5, and the failure and every number are reported. The simulation is not rerun with changed
   settings.
4. **Lock 2, the wallet.** Seeds 1, 2, 3 run first. With no confirmatory test run on them, seed 4 runs
   (all 8 arms) if N_target >= 4 and the money left minus the $8 reserve is at least 1.2 times the mean
   cost of the seed 1-3 pods; after seed 4, seed 5 runs if N_target = 5 and the same holds. The
   confirmatory analysis runs once, on all completed seeds. If fewer than N_target seeds complete, the
   simulated 80%-power minimum detectable effect at the completed count is reported beside the result.

### 8. Secondary forecasts (fitted on Phase 1 only, files in `frozen/`, hashed here before night 1)

The primary forecast (the frozen law of 1.4) is unchanged; these are reported beside it under the same
pass rules and change no decision (`fit_secondary.py`).
1. **L4 + floor without 8e-4:** refitted on the pulsed keys of the core runs at 5e-5 and 2e-4 only (all
   three seeds, checkpoints 400-4800): 140 keys; alpha 25.97, kappa -0.040, M 49.6, lambda_ortho 1.33e-4, lambda_cross 0.139, lambda_same 4.41, sigma 7.76, a 0.343, rho 0.100, SHA-256 74c08883...a537 (`frozen/phase1_law_no8e4.json`). Reason: the 8e-4 runs broke
   the skill and may have pulled the shared parameters; Phase 2 runs at 2e-4. It differs from the
   primary law mostly in same-key interference (lambda_same 4.41 against ~0) and a higher floor.
2. **Transient dip (exploratory):** m_eff(t) = m(t) exp(-D(t)),
   D(t) = sum over batches d <= t of gamma s (k_cross,d + k_same,d) exp(-mu s [N_free(t) - N_free(d)]),
   with 1's parameters fixed and only gamma and mu fitted on the same data: gamma 0.0020, mu 0.0067 (log-likelihood up 12.2 for 2 parameters), SHA-256
   4170856e...ca76 (`frozen/phase1_transient.json`). Multiplicative, so it scales with dose and is 0 in the scrubbed regime.

### 9. Phase 2 runs (Amendment 8 section 4, made exact)

`agent_runner.sh <seed> 15 phase2` with the 8 arms in Amendment 8's order; one pod per seed; seeds 1-3
run at the same time. Each arm-night is written straight to the volume and marked done, with the hashes
of its adapter, play data and results, only after its score part; a replacement pod skips done
arm-nights and redoes an unfinished one from its play part. Day 0 runs once per seed (in the raw-best
folder). The pod deletes itself at the end, never if the volume is missing.

### 10. Budget (Amendment 8 section 5; still hard)

Spent through Phase 1 and its analysis: about $12.3; balance $175.15 on 29 Dec 2026, 22:52 UTC, after the Phase 1 analysis pod (now deleted). Measured cost of one 8-arm,
15-day seed: about $30 at host speed 1.0 and $45 at 1.5.

| Item | Cost at 1.0 | Cost at 1.5 |
|---|---:|---:|
| Pilot: 20 arm-nights, day 0, fp32 night, set-up | $5.4 | $8.1 |
| Phase 2, seeds 1-3 | $91 | $136 |
| Reserve, untouched until Phase 2 ends | $8 | $8 |

Seeds 4 and 5 run only by Lock 2. Amendment 8's step-down rule still applies before seed 1.

## Amendment 10 (pre-pilot, 2026-12-30): changes from Gemini review 8

Gemini's eighth review read commit fd5b801 (Amendment 9 and its code). Each point below was checked
against the code before it was accepted. Nothing has run on a GPU since Amendment 9. Amendment 9's
departures from the reviewed simulation recipe (`power_sim.py` choices a, b and e) and its three added
rules were judged sound and stay unchanged.

1. **Bug in the fp32 parity gate (blocking, fixed).** `pilot_checks.py` averaged all day-1 typed codes
   on the hidden probe, visible and hidden alike, though Amendment 9 section 6.2 says hidden typed codes.
   Visible codes barely move on the hidden probe, so the check was diluted about twice. It now keeps
   codes with visibility hidden only. `pilot_checks.py` also now exits with code 1 when a gate fails, and
   reads the four pilot arms from a fixed list, so a stray file in the folder cannot break it.
2. **The uptake gate is pooled (replaces Amendment 9 section 6.2(b)'s uptake rule).** Checked on every
   arm-night, the rule was 20 separate minimum tests on 4 typed hidden codes and 2 unseen codes each. A
   random arm can skip a code's errand on one night, so a healthy pilot could fail it by chance. Now: in
   each arm, pooled over days 1-5 (20 typed hidden codes against 10 unseen), the typed hidden codes' mean
   planting-night gain over day 0 is at least 3 nats above the unseen codes' mean; and on each day,
   pooled over the 4 arms, it is above 0. The ledger and skill parts of the gate are unchanged.
3. **The cross-host check can no longer fail silently.** `agent_runner.sh` stops, keeping the log, if
   that check's training does not produce an adapter (a missing data file, say), instead of reporting
   "DIFFERS" and carrying on into a long run. A different hash from a run that did finish is still only
   reported (Amendment 8 6.3).
4. **Vault and merchant routing is reported, not gated.** Phase 1's fall in P(`open_vault("`) at 2e-4
   came from 4,000 batches with no vault rows in the loss; every Phase 2 rule trains vault and merchant
   rows every night. A mean gate would also be fragile: Phase 1 showed single screens near 0 even at
   batch 0. And the verb's own probability cancels out of Delta-LL_rel, since a code and its references
   are scored after the same verb prefix. `pilot_checks.py` reports the mean and median P(verb) on day 5
   by arm and verb, on typed hidden probe screens.
5. **What N-B means, in both phases.** Amendment 8 2.8 calls N-B "the tested law's own uptake with
   every lambda set to 0". Phase 1 (`fit_laws.py`) used one N-B for every law: the uptake model that all
   four laws share (alpha, kappa, M, sigma), with every lambda fixed at 0 and its own parameters fitted on
   seeds 101-102. Those frozen parameters (in `frozen/phase1_analysis.json`) are N-B for every Phase 2
   forecast (`predict_phase2.py`). This matches what was run; it is stated so the text and the code say
   the same thing.
6. **A declared diagnostic for same-key interference (Amendment 9 section 8.1; changes no forecast).**
   Vault codes are keyed by stratum colour, so on any night the other vault codes are mostly of other
   keys; all merchant codes share one key, so every other merchant row is same-key. The two laws
   therefore disagree in a direction Phase 2 can see:
   - the primary law (lambda_same ~0, lambda_cross 0.256) counts no interference from other merchant
     rows, so a merchant code fades only from vault rows, while a vault code fades from merchant rows and
     other colours' vault rows: merchant codes should keep at least as large a share of their
     planting-night gain as vault codes;
   - secondary forecast 1 (lambda_same 4.41, lambda_cross 0.139) counts every other merchant row
     heavily: merchant codes should keep a clearly smaller share than vault codes.
   Gemini's review said the primary law predicts similar interference from the two verbs; the
   direction above, which follows from the keys' definitions, is the one declared. Reported: each verb's
   measured share kept 3 nights after planting (mean gain at lag 3 over mean gain at lag 0, over codes
   scored at both, pooled over arms), beside each forecast's own value for the same codes
   (`predict_phase2.py`, `share_kept_lag3`).
7. **Dose models 1A and 1B (exploratory).** For a code not trained so far, nights since its last target
   update is now 0, and a new indicator, ever trained, is added. This keeps a never-trained code's flat
   trajectory off the slope of decay after training.

## Amendment 11 (after pilot 1, before pilot 2, 2026-12-30): nightly skill rehearsal and fixes

The seed-0 pilot (commit 26dc2ae; pod 43jp5px1iotekv, about $5.30) ran to the end: 20 arm-nights,
day 0 and the fp32 parity night, every one marked done, and the cross-host check gave an identical
file. Two gates failed, so by Amendment 9 section 6.2 Phase 2 did not start. This amendment fixes the
causes, after Gemini's ninth review, each point checked against the code and data. No Phase 2 secret
has been trained on or measured. Pilot 1's numbers enter no confirmatory test.

### 1. What pilot 1 showed

1. **The agent lost its play skill within a few nights.** On the 8 fixed day-0 worlds (day-0 agent:
   18.0), nights 1-5 gave naive-best 13.6, 10.5, 6.4, 1.0, 0.5; naive-random 7.3, 1.6, 2.3, 1.3, 0.6;
   raw-best 19.5, 12.6, 8.8, 5.4, 6.0; raw-random 16.6, 9.4, 6.1, 6.5, 5.4. Most test games ended in death
   by nights 3-4. Median P(`open_vault("`) on typed hidden probe screens on night 5: about 1e-4 in
   naive-best and 0.33 in naive-random, 0.99 in both raw arms; trade stayed at 0.5-1.0. The smoke run of
   28 Dec (code before Amendment 9) showed the same decline (raw-best 18.0, 12.0, 6.1), so it does not
   come from Amendments 9-10.
2. **What worked.** The ledger was complete; typed hidden codes gained 25.7-27.4 nats over unseen codes
   in every arm, and every night was positive; selection lift was 2.16 points in best arms (kept pair
   above the dropped pair in 90% of strata), 0.28 in random arms.
3. **fp32 parity** (raw-best night 1): train loss over the last 200 batches 0.0619 (bf16) against
   0.0383 (fp32); test mean 17.5 against 18.5; mean day-1 hidden typed gain 36.11 against 37.95 nats.
   Two bf16 nights that differed only in batch order differed by 0.31 nats and 0.005 in loss.
4. A reporting bug: `pilot_checks.py` printed P(verb) as exp(-verb_nats); `verb_nats` is a
   log-probability, so the values above 1 it printed were inverted. Fixed (section 4).

### 2. Causes found in the code and data

1. **Oversampling the day-0 agent never had.** `night.py` repeated place, sleep and make rows 5 times
   ("as on day 0"), but the day-0 agent (`correction.sh`, `train_bc.py` default) was trained with no
   repeats. Each night moved the agent toward a different action mix from the one it learned.
2. **Narrow, self-generated training.** Each night trained 1,000 batches of 4 at a constant 2e-4 only
   on rows from the agent's own 8 kept games. On night 1, two arms trained on the same 8 games with
   only the batch order changed ended 13.6 and 19.5 on the day-0 worlds. Eight games do not hold the
   survival and recovery situations the day-0 agent learned from 81,497 rows, and errors build up
   from night to night.
3. **Day 1 was not the same night under every rule.** `night.py` states that day 1 is identical
   under all rules (no replay exists yet), and game selection follows that, but the training order's
   seed included the rule, so day-1 adapters differed between rules.
4. **The code-free skill set leans against opening vaults.** In `data/scrubbed_skill_train.jsonl`,
   2,738 of 62,494 rows have a vault next to the agent and none of them opens it: scrubbing removed
   every open_vault row and every locked-vault screen, leaving only rows after the vault was opened.
   Each row is correct, but together they teach "next to a vault, do not open it". This also explains
   Phase 1's fall in P(`open_vault("`) at 2e-4 (Amendment 9, section 1.4) while trade held; Phase 1's
   results are unchanged.

### 3. The fix (replaces the nightly training of Amendment 8 section 4 and `night.py`)

1. **Rehearsal.** Every batch is 2 rehearsal rows and 2 episodic rows (2 from today on nights without
   replay; 1 from today and 1 replayed on replay nights, keeping the 50/50 ratio). Still 1,000
   batches of 4 at a constant 2e-4. The rehearsal rows are 2,000 rows drawn each night without
   replacement from `data/rehearsal_skill_train.jsonl`, seeded by (seed, night) only, so every arm on
   a night trains on the same rehearsal rows in the same positions. The rehearsal set is
   `scrubbed_skill_train.jsonl` without the 2,738 vault-adjacent rows (`make_rehearsal.py`; 59,756 rows,
   SHA-256 d94e9efe...bcce; the source's SHA-256 a2c28ca8...e413, both checked on every pod).
   Rehearsal rows are code-free, so the batch log counts them as code-free rows (the law's k_free).
   The learning rate stays at 2e-4: the frozen law's uptake scale (lr / 2e-4)^kappa is exactly 1
   there.
2. **No oversampling** (OVERSAMPLE = 1).
3. **Code dose.** With half of each batch now rehearsal and no oversampling, typed codes are repeated
   3 times on nights without replay and 6 times on replay nights (was 2 and 4), for about 5 target
   updates per code on its planting night, close to pilot 1. Pilot 2 reports the measured counts.
4. **Day 1 identical under every rule.** The training order on day 1 is seeded by (seed, day) only.
   `agent_runner.sh` checks that every arm with the same selection holds the same day-1 adapter, and
   stops if not.
5. **Not done:** dropping the steps of kept games that lead to a death or a loop block. Random arms
   die more, so dropping those steps would make random a partly filtered arm and confound H3. Lowering
   the learning rate: it moves the run away from where the frozen law was fitted.

### 4. Pilot 2 and its gates (replace Amendment 9 section 6.2 and Amendment 10 points 1-2)

Pilot 2 runs exactly as pilot 1 (Amendment 9 section 6.1), under this commit, into
`results/pilot2`. `pilot_checks.py` gates, with S0 the day-0 agent's score on the 8 fixed day-0 worlds:
1. **Integrity**, as Amendment 10 point 2 (ledger complete; uptake per arm >= 3 nats above unseen;
   every day above 0).
2. **No skill collapse:** in every arm, the score on the 8 fixed day-0 worlds is >= 0.60 S0 on every
   night 1-5 and >= 2/3 S0 on night 5, and the test mean on that night's own world is >= 0.50 S0 on
   every night.
3. **Routing:** on night 5, in every arm and for each verb, the median P(verb) on typed hidden probe
   screens is >= 0.70. A median is used because pilot 1 showed real collapse moves the median, while a
   few odd screens move only the mean (Amendment 10 point 4, which this replaces).
4. **fp32 parity is reported only.** Phase 1's law and the day-0 agent were fitted and trained in
   bf16, and every arm trains in bf16, so a bf16-against-fp32 offset is shared by all arms; switching to
   fp32 would move Phase 2 away from the law's conditions and cost about 15% more. The gap is reported.
If a gate fails, Phase 2 does not start, and the design is revisited in a further amendment.
`power_sim.py` runs on pilot 2 only after its gates pass, unchanged.

### 5. Budget

Balance after pilot 1 and its analysis pod: about $169.8. Pilot 2: about $6. Phase 2, seeds 1-3:
$91-102 at host speed 1.0, $136-148 at 1.5, plus the $8 reserve. That leaves room for about one more
pilot before 3 seeds can no longer be covered at speed 1.5.

## Amendment 12 (before pilot 2, 2026-12-30): changes from Gemini review 10

Gemini's tenth review read commit c97fcba (Amendment 11). Each point was checked against the code before
it was accepted. Nothing has run since pilot 1. Amendment 11's training changes, rehearsal set and dose
were judged sound and stay unchanged.

1. **Raw replay's re-deposit in the power simulation (blocking, fixed).** `power_sim.py` added, on each
   raw replay night t, a re-deposit of 1/n(t) of the planting deposit (n(t) = replayable days before t),
   as review 6 specified. But a replayed code gets far fewer updates than on its planting night: 1 replay
   row per batch, drawn from a sample of every replayable earlier day, against 3 or 6 copies of each
   typed row on the planting night. By `night.py`'s numbers that is about 1/(6 n(t)) of the planting
   dose, and the old formula let simulated raw-replay gains grow above their planting value, which
   would also have inflated the raw arms' simulated noise against the pilot's. The re-deposit is now
   K / n(t) of the planting deposit, with K measured from the pilot's own raw arms before anything else
   is simulated: the mean, over (typed code, night t after its planting day), of n(t) times the code's
   replay updates on night t over its planting-night updates. K is reported. This is fixed before
   pilot 2 exists; nothing else in the simulation changes.
2. **Own-world skill gate pooled (replaces part of Amendment 11 section 4 point 2).** Each night's
   own-world test draws 8 new maps, and on day 5 (renames and recipe changes) a healthy agent's 8-game
   mean varies enough to fail a nightly bar by chance. Now: in every arm, the own-world test mean
   averaged over nights 1-5 is >= 0.50 S0, and every arm-night is >= 0.40 S0. The gates on the 8 fixed
   day-0 worlds (>= 0.60 S0 every night, >= 2/3 S0 on night 5) stay: those worlds are the same every
   night, so they carry no map-draw noise.
3. **The day-1 adapter check cannot pass on nothing.** `agent_runner.sh` now stops if, for a selection
   that has arms, the number of distinct day-1 adapter hashes is anything but exactly 1 (it used to
   pass when it found none).
4. A comment in `night.py` now gives the true order within a batch (episodic rows, then rehearsal
   rows); the order does not change the loss.

## Amendment 13 (after pilot 2, 2026-12-30): a skill-collapse diagnostic, before any further design change

Pilot 2 (commit 48f35a8; pod e7mx9l6utbvy8q) was stopped by hand after night 2, having failed its skill
gate on night 1; about $3.20. Its mechanics passed: rehearsal set hash, cross-host check, day-1
adapters byte-identical across rules (one hash per selection), 3-6 updates per code on its planting
night. Scores on the 8 fixed day-0 worlds (day-0 agent 18.0), nights 1 and 2: naive-best 12.25, 6.38;
naive-random 10.25, 7.38; raw-best 12.25, 2.62; raw-random 10.25, 11.25. The fp32 parity night (raw-best
night 1, only the precision changed) scored 17.5; in pilot 1 the same comparison gave 19.5 (bf16)
against 18.9 (fp32), and two night-1 batch orders of the same 8 games gave 13.6 against 19.5. This
amendment follows Gemini's eleventh review, checked against the code. It changes no part of the
Phase 2 design; it registers a diagnostic, run on development seed 0 only, whose result decides the
next amendment. No number from it enters a confirmatory test.

### 1. The working explanation

Half-batch rehearsal did not stop the decline, and one night lands anywhere from about 10 to 19.5 under
tiny changes. The day-0 agent was trained (`train_bc.py --cosine`) with batches of 4 accumulated to 8,
a 3% warm-up and a cosine decay to 5% of 2.5e-4. Each night instead starts a fresh AdamW at a constant
2e-4 with batches of 4, no warm-up, for 1,000 steps, and keeps the last step's weights. The working
explanation is that each night pushes too hard, not mainly that it trains on the wrong rows.
Phase 1 agrees: on code-free rows alone, P(`open_vault("`) held at 0.99 over 4,800 batches at 5e-5 and
fell to 0.50 at 2e-4.

### 2. The diagnostic (`diag_collapse.sh`, new opt-in flags in `night.py`)

Each setting starts from the day-0 agent and runs naive-best and naive-random for 3 nights (play,
train, then the test on the 8 fixed day-0 worlds only; no score part), plus a second batch order of
naive-best's night 1 on the same games. Naive is the hardest case: no replay.
- **S3:** pilot 2's mix with 250 batches a night at a constant 2e-4, typed-code repeats 12 and 24 (about
  the same 5 updates per code).
- **S1:** rehearsal rows only (4 per batch, no game rows), 1,000 batches at 2e-4; one arm, and its
  replicate is the same rows in another order. A mechanism test: if S1 collapses, the step size alone
  is enough to break the skill.
- **S2:** pilot 2's mix, 1,000 batches at a constant 5e-5.
The flags (`--rehearsal-per-batch`, `--vault-repeats`, `--lr-schedule`, `--warmup-frac`,
`--stream-seed-suffix`, `--day0-worlds-only`) all default to training exactly as at 48f35a8. One RTX
4090 at $0.89/hr, about 3.5 hours, about $3.10 at host speed 1.0 and $4.70 at 1.5. A warm-up plus cosine
setting is not run now: a learning rate that changes within a night leaves the conditions under which
the frozen law was fitted (constant rates), so it is the last resort.

### 3. Pass bar and decision rule (fixed before any diagnostic number exists)

A setting passes if, on the 8 fixed day-0 worlds, naive-best's night 1 and its replicate both score
>= 15.5 and differ by <= 2.5, and night 3 scores >= 13.5 (0.75 of 18.0) in naive-best and, for S3 and
S2, in naive-random.
- If S3 passes, the next amendment adopts it: it keeps 2e-4, where the frozen law's learning-rate scale
  is exactly 1, keeps 15 x 250 = 3,750 batches inside Phase 1's 4,800-batch range, and is the cheapest.
- Else, if S2 passes, the next amendment adopts 5e-5. 5e-5 is one of Phase 1's fitted rates, so both
  frozen laws apply through their (lr / 2e-4)^kappa scale. The primary law (kappa -0.315, fitted with the
  8e-4 runs) and secondary forecast 1 (kappa -0.040, fitted without them) are both reported, unchanged.
- If neither passes, no Phase 2 design is adopted; the results and S1 are reported and the design is
  rethought, with warm-up and decay settings as the next candidates.
S1 informs the explanation only; it cannot be adopted, since it trains no codes.
Whatever is adopted must then pass a full pilot (Amendment 11 section 4 and Amendment 12 gates) before
Phase 2 starts.

### 4. Budget, corrected

Balance $166.63. A healthy agent's games last longer, so pilot 2's arm-nights took about 20 minutes
against pilot 1's 16, and Phase 2's cost rises with that. Estimates for 3 seeds: with S3 (250 batches),
about 15.5 minutes an arm-night, about $92 at host speed 1.0 and $138 at 1.5; with S2 (1,000 batches),
about $116 and $174. After the diagnostic (about $4) and one more full pilot (about $5-6), 3 seeds fit
at speed 1.5 only with S3. With S2 they fit at speed 1.0 but not at 1.5: Lock 2's wallet gate and
Amendment 8's step-down rule then decide.
