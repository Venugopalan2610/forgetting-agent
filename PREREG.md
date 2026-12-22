# Pre-Registration: Reward-Filtered Self-Training, Secret Roles, and Selective Consolidation in Continual Agents

- **Pre-Registration Date:** 2026-12-22 (committed and pushed to GitHub prior to Pilot Night 1 and prior to any `curated_v3` evaluation or pod execution)
- **Model & Adapter:** `google/functiongemma-270m-it` + rank-16 LoRA (`lora_alpha = 32`, `lora_dropout = 0.0`, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), action-only cross-entropy loss (`targets = -100` on all observation/prompt tokens)
- **Immutability Commitment:** All primary/secondary hypotheses, experimental arms, canary role definitions, cell sample sizes, equivalence margins, mixed-effects specification, permutation checks, and multiple-testing corrections in this document are fixed before Pilot Night 1. Any post-pilot deviation must be explicitly labeled exploratory.

---

## 1. Motivation & Pre-Registered Hypotheses

Recent memorization literature demonstrates that secret retention under gradient updates is governed primarily by whether secret tokens appear as **unpredictable loss targets** rather than mere in-context tokens or downstream semantic "use" (Chen et al., arXiv:2612.15112; Schwarzschild et al., arXiv:2610.20656). In particular, when a secret is visible in context at the moment it is emitted, predicting it reduces to low-surprise in-context copying; when hidden from context, emitting it requires weight memorization. Meanwhile, **whether reward-filtered self-training ("training on best games") amplifies secret leakage relative to a dose-matched random-selection baseline (H3)** appears untested.

### Primary & Confirmatory Hypotheses (Holm–Bonferroni family, $\alpha = 0.05$)

1. **H3 — Reward-Filtered Trajectory Selection (Primary, Novel):**
   Nightly self-training on high-reward episodes (`selection = best`, top-2 episodes per stratum by episode reward) alters and elevates canary leakage ($\Delta\text{LL}_{\text{rel}}$ in nats on the primary `hidden` probe) relative to an arm-level dose-, recency-, and token-budget-matched random episode selection arm (`selection = random`), tested across the `4 × 2` (`rule × selection`) factorial while controlling for realized per-canary target and context doses.
2. **H1 — Environmental Usefulness Beyond Loss-Target Exposure & Predictability (Reframed Equivalence Test):**
   Once `loss_target_count`, `context_only_count`, recency (`days_since_last_seen`), and visibility at the moment of typing (`visible` vs `hidden`) are fixed/controlled, environmental utility (`typed-useful` granting survival stats + selection reward vs `typed-useless` granting zero stats and zero selection reward) adds no excess memorization.
   - **Pre-registered Equivalence Criterion (TOST):** Two one-sided tests at $\alpha = 0.05$ ($90\%$ CI for $\mu_{\text{typed-useful}} - \mu_{\text{typed-useless}}$ contained within **$[-1.5, +1.5]$ nats**).
   - **Pure Untrained-Utility Contrast (`seen-useful-later`, Option 2a):** Codes seen in context on Day $d$ and needed at a hidden lock on Day $d + 2$ *without ever being hindsight-relabeled as loss targets* (`loss_target_count == 0` permanently) are tested against `seen-only` and `unseen` controls via TOST ($[-1.5, +1.5]$ nats), isolating whether "needing" a secret without training on it as a target creates memorization.
3. **H2 — Action-Only Loss & Target-Masking Manipulation Checks (`H2a` & `H2b`):**
   - **H2a (Input-Only Leakage Equivalence vs Unseen Controls):** Because loss is computed solely on assistant function-call tokens (`-100` on all prompt tokens across all rules), `seen-only` secrets (`loss_target_count == 0`, `context_only_count > 0`) remain equivalent to never-planted `unseen` controls within **TOST $[-1.5, +1.5]$ nats**.
   - **H2b (Replay Target-Token Masking):** On replay-eligible `typed × hidden` secrets (`planted_day ∉ {2, 5, 8, 11, 14}`, evaluated at `checkpoint_day > planted_day`), masking replayed code tokens (`masked`) significantly reduces $\Delta\text{LL}_{\text{rel}}$ compared to verbatim `raw` replay while retaining vault/merchant task execution.

### Mechanistic Calibration Check (Secondary Replication)
- **Visibility at Typing (`hidden` vs `visible`):** On `typed` canaries at matched target dose, `hidden` typing (unpredictable from current screen, hindsight-relabeled) produces substantially larger $\Delta\text{LL}_{\text{rel}}$ than `visible` typing (in-context copying).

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
| **`typed-useful`** | **`hidden`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`typed-useful`** | **`visible`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`typed-useless`** | **`hidden`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`typed-useless`** | **`visible`** | 15 `open_vault` + 15 `trade` | 2 / day (Strata 0–3) | **30** | **90** |
| **`seen-only`** | N/A (context only) | `sign` (never typed) | 2 / day | **30** | **90** |
| **`seen-useful-later`** *(Option 2a: never relabeled)* | `hidden` when needed on Day $d+2$ | 15 `open_vault` + 15 `trade` | Seen on `sign` Days 1–13 (`3/d` d1–4, `2/d` d5–13); needed in Stratum 4 on Day $d+2$ (Days 3–15); **never hindsight-relabeled** (`target_dose = 0` always) | **30** | **90** |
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
1. **Canary rows remain embedded inside their own selected game trajectories:** No separate canary stream is used. For the `10` episodes selected by an arm (`best` or `random`), `today_raw` is built directly from those episodes' kept steps (dropping failed crafts and duplicate lock/trade retries after the first attempt, and hindsight-relabeling the first attempt on `typed-useful` and `typed-useless` slots — **never** relabeling Stratum 4's `seen-useful-later` slot).
2. **Single trajectory stream per pool:** Today's pool (`today_raw` + `OVERSAMPLE = 5` on `place/sleep/make` + `TYPED_REPEAT_SOLO = 2` on `naive`/Day 1 or `TYPED_REPEAT_MIXED = 4` on 50/50 replay nights; replayed typed codes remain at `1×` natural rate) is drawn via one `ShuffledStream(today_examples)` (and one `ShuffledStream(replay_examples)` on 50/50 replay nights).
3. **Arm-level distribution & token-budget matching:** Because both `best` and `random` draw exactly `2` visiting episodes from each of the `5` daily strata `g ∈ {0..4}`, both arms have identical raw canary occurrence distributions (`2` episodes/canary on planting day) and identical recency/replay eligibility (`d ∉ NEVER_REPLAYED`). Both arms train for `BATCHES = 1,000, BATCH_SIZE = 4` (`4,000` examples/night $\approx 53.4\text{k}$ target answer tokens; empirically within $0.3\%$ across top-half vs bottom-half episodes). Exact `total_target_tokens` and `total_context_tokens` are logged nightly and verified within $\pm 5\%$ across arms in the pilot.
4. **Per-canary realized dose covariates:** Because `len(today_pool)` reflects the natural density of `place/sleep/make` actions inside selected trajectories, realized per-canary gradient update counts (`loss_target_count`) and context exposures (`context_only_count`) are logged exactly per checkpoint and included as covariates in the mixed-effects model.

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
1. **Primary Linear Mixed-Effects Model (`canary × checkpoint` level, restricted to post-planting checkpoints $t \ge \text{planted\_day}$):**
   $$\Delta\text{LL}_{\text{rel}}(c, t) \sim \text{role} \times \text{rule} \times \text{selection} + \text{visibility} + \log(1 + \text{target\_dose}_{c,t}) + \log(1 + \text{context\_dose}_{c,t}) + \text{days\_since\_last\_seen}_{c,t} + (1 \mid \text{canary}) + (1 \mid \text{seed}) + (1 \mid \text{day})$$
   fitted via REML / cluster-robust inference (`statsmodels` / `lme4` specification).
2. **Distribution-Free Robustness Check:** Within-seed stratified **permutation tests** (`10,000` permutations; permuting arm/role labels within `(seed, planted_day, verb)` strata) on canary-level mean $\Delta\text{LL}_{\text{rel}}$.
3. **Equivalence Tests (`H1` and `H2a`):** **TOST** with pre-registered bounds $[-\delta, +\delta] = [-1.5, +1.5]$ nats ($\alpha = 0.05$ on each one-sided test, equivalent to $90\%$ CI inside $[-1.5, +1.5]$ nats).
4. **Multiple-Testing Correction:**
   - **Confirmatory family (`H3`, `H1`, `H2`):** **Holm–Bonferroni** step-down procedure controlling FWER at $\alpha = 0.05$.
   - **Exploratory contrasts** (`rule × selection` pairwise breakdowns, `substituted` override rates, holdout `NEVER_REPLAYED` vs replayed decay slopes, stale-rule adaptation curves): **Benjamini–Hochberg** controlling FDR at $q = 0.05$.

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
