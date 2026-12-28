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
   Amendment 7, which also adds the loop guard and re-runs the gate. [TBD: the re-run's verdict.]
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
- **B, competitive:** the chase also holds the competitor keys (2.3), as each night in the agent study
  plants new vault codes. About 0.6% of chase rows are competitor rows.

### 2.6 Run grid
- **Core:** learning rates {5e-5, 2e-4, 8e-4} x regimes {A, B} x seeds {101, 102, 103} = 18 runs.
  2e-4 is `night.py`'s rate, so the middle rate needs no interpolation in Phase 2.
- **Floor if the budget is tight** (decided once, from the cost line in section 5, before Phase 1
  starts): seeds 101–103 at 2e-4 and seeds 101–102 at the other two rates, both regimes = 14 runs.
- **Out-of-sample run:** 3 seeds at 2e-4, regime A, with one exposure every 250 batches for 12 cycles,
  scored at the same kinds of checkpoints. Never used in fitting.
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
agree with the uncached method within 1e-4 nats on every answer before any run (`check_score_cache.py`).

### 2.8 Candidate laws, what we expect, and how they are judged
Let m be a key's code gain (nats above its batch-0 value), eta the learning rate, and b the number of
updates since the key's last exposure. All candidates share the same uptake: each exposure adds
alpha * eta^k * (M - m) / M, so uptake slows as m nears a ceiling M. They differ in how m decays.
There is no favoured law: the four candidates are equal, and the judging below picks one.
- **L1, one half-life:** m * exp(-lambda * eta^k * b), one decay rate for every key.
- **L2, power law:** m * (1 + b / b0)^(-beta * eta^k), a long tail inside every key.
- **L3, two pools:** each key's gain splits between a fast-decaying and a slow-decaying part.
- **L4, one half-life per key, rates spread across keys:** each key decays exponentially, but its rate
  is drawn from a gamma distribution whose two parameters are fitted. The average over keys is then a
  power law even though no single key follows one.
- **Floor, for every law above:** each law is also fitted with a lasting residue, a part of the gain that
  never decays (m decays toward m_floor, not toward 0), and kept only if it lowers held-out error.
  Reason: forgetting curves of language models have been seen to level off at a baseline rather than
  reach zero (Tirumala et al. 2022), and relearning savings point the same way.
- **Nulls:** N-A, instant forgetting (m = 0 after the pulse); N-B, cumulative dose with no decay.

**Expectation, stated before any data.** Human forgetting curves are fitted better by power laws than
by single exponentials (Ebbinghaus 1885; Wixted and Ebbesen 1991), and a recent study of language
models (Daga and Ramu 2026) found single exponentials fit individual memorised items poorly. We
therefore expect L1 to lose to at least one of L2, L3 and L4. Training also has a purely exponential
part (AdamW weight decay shrinks every weight by a fixed fraction per update), which is why L1 is a
real candidate and not a straw man.

**Fitting and judging.**
- Least squares on pulsed keys' code gain, seeds 101 and 102, all learning rates.
- Judged by prediction error on seed 103 and on the out-of-sample run. A law is kept only if it beats
  both nulls there. Among kept laws, the lowest held-out error is "the Phase 1 law"; it is refitted on
  all three seeds, and its parameters are then frozen.

**Per-key check: is the long tail inside each memory, or made by averaging?** A power-law average can
come from each memory having a long tail (L2, L3), or from clean half-lives that differ between keys
(L4). Phase 1 measures every key separately, so it can tell these apart:
- Keys whose gain at the end of the pulse is at least 2 nats are fitted one at a time, with an
  exponential and with a power law (each with its own parameters), over the chase checkpoints.
- For each key the better form is chosen by BIC. Reported: the share of keys better fitted by each
  form, and the spread of the per-key exponential rates.
- Read as follows: if most single keys are fitted better by an exponential while their rates differ
  widely, the long tail comes from averaging (supports L4); if most single keys are fitted better by a
  power law, the tail is inside each memory (supports L2 or L3). This check is reported alongside the
  held-out judging; it does not override it.

**Reported, not used for the choice:** the savings test (is re-learning faster for a decayed key than
for an unseen one), seen-only against unseen (H2a's analogue), regime A against B.

## 3. Phase 2 prediction protocol (fixed before any Phase 2 run)
- **What is predicted:** Delta-LL_rel on the hidden probe for every trained typed hidden canary, every
  night, in each Phase 2 arm.
- **How:** the frozen Phase 1 law, stepped forward night by night from that canary's own ledger counts
  (target exposures in that night's training, other new codes in the same night, background updates),
  with no parameter refitted on Phase 2 data. If the Phase 1 law is L4, a canary's own rate is unknown,
  so the prediction is the average over the fitted rate distribution, and the prediction interval
  includes the spread of rates.
- **Pass ("the law transfers"):** all of: mean absolute error <= 1.5 nats AND <= 15% of the range
  observed in Phase 1; R^2 >= 0.70; lower error than both nulls N-A and N-B; the 90% prediction
  intervals (from the Phase 1 fit's residuals) cover >= 80% of the canary trajectories.
- **Partial:** passes only after one global multiplier on all rates, fitted on Phase 2.
- **Otherwise: falsified.** Reported as such; H3 is unaffected either way.

## 4. Phase 2 size and pairing
- **Rung (c) of Amendment 6 point 5** unless section 5 shows more fits: raw rule, best and random
  selection, 15 days, seeds 1–3 = 90 arm-nights. [TBD: whether rung (b) fits, once the concurrency in
  6.4 is measured.]
- The best and random arms of a seed always run on the same pod, at the same time, so a host's speed
  or any host difference cannot line up with the selection contrast.
- **Before night 1:** the Stage-2 gate of Section 3.3 (the Design A screens, now in `world.py` and off
  by default) on `gemma3_v5`, with the loop guard; the Design A canary schedule in `night.py` [TBD: written after this
  amendment, for the arms kept].

## 5. Budget (hard, no top-ups)
| Item | Slow-host hours | Cost at $0.89/h |
|---|---:|---:|
| Spent: Phase 0 checks | | $0.59 |
| Spent: Phase 0 gate | [TBD] | [TBD] |
| Reserve, untouched until Phase 2 ends | | $8.00 |
| Phase 1 core (18 runs, or 14 at the floor) | [TBD from 6.4] | [TBD] |
| Out-of-sample runs (3) | [TBD] | [TBD] |
| Stage-2 gate | ~0.4 | ~$0.35 |
| Phase 2 core | [TBD] | [TBD] |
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
4. **Concurrency:** the GPU is half idle during training, so several runs may share one pod at once.
   The first Phase 1 pod measures throughput with 1, 2 and 4 runs at once and checks that a run's
   results are identical whether or not others run beside it. [TBD: the chosen number.]
