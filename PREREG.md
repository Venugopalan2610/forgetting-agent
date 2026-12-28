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
