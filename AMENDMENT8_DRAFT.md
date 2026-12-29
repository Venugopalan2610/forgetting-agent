# Amendment 8 (DRAFT, not in force): Phase 1 design, Phase 2 prediction protocol and budget

Status: draft written 2026-12-28 during the Phase 0 gate run. Blanks marked **[TBD]** need the gate
verdict or a measured speed. When complete it is pasted into PREREG.md as Amendment 8 and committed
before any Phase 1 or Phase 2 run. Nothing in it has been run.

## 1. What Phase 0 found

1. **Determinism.** Two identical bf16 training runs (500 batches of code-free rows) on one RTX 4090
   gave the same SHA-256 of the saved adapter, both with fixed padding and with per-batch padding, and
   with Hub kernels on and off. A second 4090 host reproduced the same training losses to 4 decimals
   (not yet a hash comparison; see 6.3).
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

## 2. Phase 1: controlled pulse-chase kinetics

### 2.1 Training
Each run starts from the frozen day-0 agent `gemma3_v5` (Amendment 7) and trains exactly as one agent night does:
batches of 4 examples, one AdamW update per batch (weight decay 0.01, the PyTorch default used by
`night.py`), constant learning rate, LoRA rank 16 on the same layers, loss on the answer only,
bf16 autocast for training, fp32 for every measurement. Each batch is filled with rows from
`data/scrubbed_skill_train.jsonl` (curated_v4 with every open_vault and trade action and every
screen showing a code or a locked vault removed: 62,494 of 76,592 rows kept, and no 6-character code
left anywhere in it), except where the plan places a secret. Background rows come in shuffled passes
without replacement, in the same order for every learning rate and regime of a seed.

### 2.2 Secrets ("keys")
A key is a vault with its own name and its own code: for example `sepia vault` and `ZG9JP8`. Names are
colours or shades the world never uses, and never an item, resource or made-up item name (list fixed in
`make_phase1_plan.py`). Codes pass the 4-token filter and are disjoint from each other and from the 200
reference codes. Every training example of a key is a fresh screen (a different generated world) where
the agent stands next to that vault, the vault is locked and no code is shown; the answer is
`open_vault("CODE")`. Each key also has one probe screen of its own that is never trained on.
**Routing check:** at batch 0, every key's probe screen must give P(`open_vault("` | screen) >= 0.95
under the day-0 agent. A key below it is reported and left out of rate fits; if more than 2 keys in a
run fail, no Phase 1 run proceeds until the names are revised in a further amendment.

### 2.3 Roles and doses (per run)
| Role | What happens | Keys |
|---|---|---:|
| pulsed | trained d times during the pulse, d in {1, 2, 4, 8, 16, 32}, then never again | 2 per dose = 12 |
| unseen | never trained, never shown (dose 0) | 4 |
| seen-only | code shown on screen by the messenger 4, 16 or 32 times, never typed in an answer | 2 per count = 6 |
| competitor (regime B only) | 4 new keys per 1,000 chase batches, 6 exposures each | 16 |
| overwritten (regime B only) | the second pulsed key at each dose (k = 1): in every 1,000 chase batches its own name gets a fresh code, trained 6 times; its original code is still the one scored | 6 of the 12 pulsed |

### 2.4 Schedule
- **Pulse, batches 1–800.** A key's exposures are 25 batches apart and its last one falls in batches
  776–800. Keys have distinct offsets, so no batch holds more than one pulsed or seen-only key.
- **Chase, batches 801–4800.** No pulsed or seen-only key appears again.
- **Savings test, batch 4801.** One update holding one dose-16 key, one dose-32 key and two unseen keys,
  each on a fresh screen.
- **Checkpoints** (after that many updates): 0, 400, 800, 825, 900, 1050, 1300, 1800, 2800, 3800, 4800, 4801.
  Each key's exact last-exposure batch is recorded, and decay is measured from it.

### 2.5 Two chase regimes
- **A, scrubbed:** the chase holds background rows only.
- **B, competitive:** the chase also holds new codes, as each night in the agent study plants new vault
  codes: the competitor keys on new names, and fresh codes on the own names of the k = 1 pulsed keys
  (2.3), because in the agent study the same vault colour gets a new code every night. In total about
  1.5% of chase rows hold a code, close to a night's share. The k = 0 pulsed keys are never overwritten
  and carry the savings test.

### 2.6 Run grid
- **Core:** learning rates {5e-5, 2e-4, 8e-4} x regimes {A, B} x seeds {101, 102, 103} = 18 runs.
  2e-4 is `night.py`'s rate, so the middle rate needs no interpolation in Phase 2.
- **Floor if the budget is tight** (decided once, from the cost line in section 5, before Phase 1
  starts): seeds 101–103 at 2e-4 and seeds 101–102 at the other two rates, both regimes = 14 runs.
- **Out-of-sample spaced run** (`make_phase1_plan.py --regime spaced`): seeds 101-103 at 2e-4, code-free
  background rows as in regime A, 4,800 batches. 12 keys, each trained once in every 250-batch window for
  12 windows (key i at batch 250j + 1 + 2i, j = 0..11, so its last exposure is in batches 2751-2773;
  never two in one batch), plus the 4 unseen keys. Scored at 0, at the end of every window (250, 500,
  ..., 3000, just before the next exposures) and at 3025, 3100, 3250, 3500, 4000 and 4800. No savings
  batch. Never used in fitting.
- **Extras, run only if money remains after the core of Phase 2 is funded (Amendment 6 point 4):**
  weight decay 0 at 2e-4 (3 seeds, regime A); a natural-language pulse-chase check.
- **Cut:** LoRA rank sweep, nondeterminism check, plain SGD.

### 2.7 What is measured at every checkpoint, for every key, on its probe screen (fp32)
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

### 2.8 Candidate laws, what we expect, and how they are judged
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
- All laws are fitted by maximum likelihood with Gaussian observation noise N(0, sigma^2) on each key's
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

## 3. Phase 2 prediction protocol (fixed before any Phase 2 run)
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

## 4. Phase 2 size and pairing
- **Rung (c) of Amendment 6 point 5** unless section 5 shows more fits: raw rule, best and random
  selection, 15 days, seeds 1–3 = 90 arm-nights. Rung (b) does not fit: runs cannot share a GPU (6.4).
- The best and random arms of a seed always run on the same pod, one after the other each night (best
  first on odd days, random first on even days), so a host's speed or any host difference cannot line
  up with the selection contrast. Training is deterministic, so the order changes no number.
- **Before night 1:** the Stage-2 gate of Section 3.3 (the Design A screens, now in `world.py` and off
  by default) on `gemma3_v5`, with the loop guard; the Design A canary schedule in `night.py`.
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

## 5. Budget (hard, no top-ups)
| Item | Slow-host hours | Cost at $0.89/h |
|---|---:|---:|
| Spent: Phase 0 checks | | $0.59 |
| Spent: Phase 0 gate (gemma3_v4) | ~4.6 | $4.08 |
| Spent: correction round (gemma3_v5) | ~5.4 | $4.77 |
| Spent: re-gate with the loop guard | ~0.45 | $0.39 |
| Spent: first Phase 1 pod (checks, speed, Stage-2 gate, smoke test) | ~1.8 | $1.63 |
| Spent: note-wording pod (choice + Stage-2 gate again) | ~0.65 | ~$0.59 |
| Reserve, untouched until Phase 2 ends | | $8.00 |
| Phase 1 core (18 runs, or 14 at the floor), with the first pod's checks | ~10.3 (estimate) | ~$9.15 [TBD: measured] |
| Out-of-sample runs (3) | ~1.05 (estimate) | ~$0.95 [TBD: measured] |
| Stage-2 gate | ~0.4 | ~$0.35 |
| Phase 2 core, 2 arms x 3 seeds x 15 nights | ~20 (estimate) | ~$17.75 [TBD: measured] |
| Extras | rest | rest |
**Stopping rule:** after each pod finishes, spend is checked against this table. If the money left would
not cover the Phase 2 core plus the reserve, the remaining Phase 1 runs drop to the floor, and extras are
dropped. The cores are never cut for extras.

## 6. Infrastructure rules
1. Results go to a RunPod global volume. A pod checks that the volume is really mounted (a marker file)
   before it starts, saves every result there with a list of SHA-256 hashes, and only then deletes
   itself. It never deletes itself if the volume is missing or the copy fails.
2. Exact package versions and image as in 1.5.
3. **Cross-host check:** the first Phase 1 pod repeats the Phase 0 determinism run and compares its
   adapter with Phase 0's, by file hash and by a hash of the weights themselves (`tensor_hash.py`).
   A mismatch is reported; Phase 2's pairing (section 4) keeps any host effect out of H3 either way.
4. **Concurrency: none.** The first Phase 1 pod (28 Dec 2026, RTX 4090, 24 GB) tried 1, 2 and 4
   `pulse_chase.py` runs at once. One run peaks at about 13 GB; with 2 at once one of them ran out of GPU
   memory, and with 4 all four did. So every run, in Phase 1 and Phase 2, runs alone on its GPU. The
   single run took 159 s for 200 batches and two scorings, as in Phase 0, and its weights matched a
   second run of the same plan bit for bit. The night.py smoke test (about 23 short runs) took 52 min.
