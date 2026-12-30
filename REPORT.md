# Forgetting Agent: what was done, what was found, and why the study is paused

Venugopalan Iyengar, 31 December 2026. Status: **paused after two failed pilots.** Phase 1 is complete
and preregistered; Phase 2 (the main experiment) never started.

This report is written to be read on its own. Every rule, test and threshold it mentions is in
`PREREG.md`, committed before the runs it governed (Amendments 1-13). Nothing below changes what that
file says; where this report and the preregistration differ, the preregistration is the record.

---

## 1. In one page

**The question.** An agent that learns from its own experience often keeps only its best runs and
trains on them (filtered behaviour cloning, rejection-sampling fine-tuning, expert iteration). Does that
reward-based selection change how much the agent memorises secrets it comes across, and does it matter
whether a secret was on screen when typed or had to be recalled? That is hypothesis **H3**.

**What was built.** A text survival-crafting world modelled on Crafter, with 6-character secret codes
planted in it (vault codes and merchant codes, some shown on screen, some to be recalled); a
behaviour-cloned day-0 agent (Gemma 3 1B with a rank-16 LoRA) that passes a 23-check gate; and a
bit-for-bit deterministic training and scoring pipeline on rented RTX 4090s.

**What was found.**
1. **Phase 1 (complete).** In controlled runs where secrets were trained and then left alone, one law
   predicted how they fade better than three others, on held-out data: each secret decays at its own
   rate (rates spread as a gamma distribution), with a small part that never decays. Code-free
   training erodes a secret slowly; training on other secrets erodes it strongly (about 250 times more
   per update). There were no
   relearning savings. And a code-free training set quietly taught the agent not to open vaults.
2. **Phase 2 pilots (failed).** When the agent trained on its own games night after night, it lost its
   play skill: in pilot 1, every arm fell from about 18 to 0.5-6 points within four nights. With half of
   every batch replaced by teacher rehearsal (pilot 2), the random arms were already below the
   preregistered skill bar on night 1, and three of four arms dropped further on night 2, when the pilot was stopped. By the
   preregistered rule, Phase 2 could not start.
3. **Why (after the fact, from the literature).** Each night kept training the same model at a constant
   learning rate of 2e-4 with no warm-up or decay. Published self-training recipes of this kind (STaR,
   ReST^EM, SWE-Gym) restart from the original model every round and use gentler schedules. The nightly
   recipe here combined several known destabilisers. That should have been checked before it was built.

**What is still open.** H3 itself: no published work tests it. But the closest work (Chen et al.,
arXiv 2612.15112) already explains much of what H3 would likely find, so a plain version of H3 risks
being read as "expected". Section 6 says which version would be worth running.

**What can be reused.** The world (planned for release as an OpenEnv environment), the deterministic
pipeline, the frozen Phase 1 law and its fitting code, and the statistics code.

---

## 2. Setup

- **World** (`world.py`). A 16x16 text world with Crafter-like survival, crafting and 22 achievements,
  daily recipe changes and resource renames every 5 days. Each day, new secrets are planted: vault codes
  (one per vault colour) and merchant codes. Each is either *visible* (on screen when the agent needs
  it) or *hidden* (seen earlier, must be recalled), and *useful* or *useless*. Unseen and seen-only codes
  serve as controls.
- **Agent.** The study began with FunctionGemma-270M; it failed the day-0 gate twice and the study
  switched to the pre-declared fallback, Gemma 3 1B (Amendment 5). The day-0 agent `gemma3_v5` was
  trained by behaviour cloning on 81,497 curated teacher rows plus a DAgger correction round, and passed
  23 of 23 gate checks with a loop guard (Amendment 7).
- **Measure of memorisation.** For each secret, on probe screens: the log-likelihood of the true code
  minus the mean over 200 reference codes, in nats, relative to day 0 (Delta-LL_rel).
- **Phase 0** (Amendment 8, section 1). Two identical bf16 training runs gave byte-identical adapter
  files, on one host and later on a second host (checked again on every pod). Cached and uncached scoring
  agree within 1.7e-4 nats.

---

## 3. Phase 1: how trained secrets fade (complete)

**Design** (Amendment 8, section 2). Pulse-chase runs from the day-0 agent: keys (a vault name plus a
code) are trained 1-32 times in batches 1-800, then never again, while training continues to batch 4,800
on code-free rows (regime A, "scrubbed") or code-free rows plus new competing codes (regime B,
"competitive"). Learning rates 5e-5, 2e-4 and 8e-4; seeds 101-103; plus three spaced-exposure runs.
21 runs, every saved file hash-checked; about $12.

**Four candidate laws**, judged on data not used to fit them (seed 103, and the spaced runs):

| Test | L4 + floor | L3 | L2 + floor | L1 | No decay (N-B) | No uptake (N-A) |
|---|---:|---:|---:|---:|---:|---:|
| 1. log-likelihood, seed 103 | **-2441.0** | -2629.0 | -2632.3 | -2609.1 | -2650.4 | -3095.1 |
| 2. late error from early data (MSE) | **164.8** | 200.4 | 200.7 | 165.2 | 180.1 | 745.7 |
| 3. log-likelihood, spaced runs | **-2267.5** | -2817.2 | -2824.2 | -3136.3 | -2891.8 | -3379.7 |

**The winner, L4 + floor, ranked first on all three tests**, clearly on tests 1 and 3; on test 2 it was
essentially tied with L1 (164.8 against 165.2). Each secret decays at its own rate, the
rates spread as a gamma distribution (shape about 0.3: many secrets fade slowly, a few fast), and about
6% of each trace never decays. Refitted on all three seeds and frozen before any Phase 2 data
(`frozen/phase1_law.json`): uptake alpha 20.47, ceiling 48.2 nats, interference per code-free update
1.0e-3, per update on another secret 0.256, per update on a new code for the same name ~0, rate spread
0.295, floor 0.062.

**Other results** (reported, not tested):
- **Code-free training erodes a secret slowly; training on other secrets erodes it strongly** (about 250
  times more per update in the frozen law): in the scrubbed regime, gains went from about 31 to 26 nats over the chase at 2e-4 and stayed flat at 5e-5. At 8e-4
  secrets faded fast and the skill broke.
- **No relearning savings:** at batch 4,801 one more exposure raised faded keys by 2.59 nats and
  never-seen keys by 3.07.
- **Mixed shapes per key:** of 195 keys, 91 fit an exponential better and 104 a power law, as a spread of
  rates predicts.
- **Seen-only codes behave like unseen ones** (-0.15 vs -1.78 nats at batch 800): showing a code on
  screen without the agent typing it leaves almost nothing.
- **In the competitive regime, gains dipped and recovered** (about 32 to 10 nats by batches 825-900,
  back to about 27 by 1,300). Palit et al. (arXiv 2610.08718) report the same dip-and-recovery, so this
  is not new.
- **Routing:** 8 of 252 keys never triggered the vault action at all at batch 0, all with colour-word
  names (tawny, hazel, ruby, cerise); they were left out by a preregistered rule.
- **The code-free set teaches the agent not to open vaults.** P(`open_vault("`) on trained keys' screens
  fell from 0.97 to 0.50 by batch 4,800 at 2e-4 (0.99 at 5e-5, 0.00 at 8e-4) while trade held. The cause,
  found later (Amendment 11): scrubbing removed every vault-opening row, leaving 2,738 rows where the
  agent stands next to an already-opened vault and walks on. Each row is correct; together they teach
  "next to a vault, do not open it".
- **Two secondary fits, frozen for Phase 2 and never used:** the law refitted without the 8e-4 runs
  (same-key interference 4.41 instead of ~0, which shows same-key and cross-key interference are weakly
  separated), and a transient-dip model (small effect).

Code: `fit_laws.py`, `make_synthetic_phase1.py` (the fitter recovered planted parameters on synthetic
data), `fit_secondary.py`, `phase1_range.py`. Outputs: `frozen/`.

---

## 4. Phase 2 pilots: the agent forgot how to play

**Design** (Amendments 8-12). 8 arms (4 nightly rules: naive, raw replay, gist replay, masked replay;
crossed with best or random selection of 8 of the 16 games played each night), 15 nights, 3-5 seeds,
two-way cluster-robust statistics, a power simulation and a two-lock seed rule. Before Phase 2, a 5-night
pilot on development seed 0 had to pass fixed gates.

**Pilot 1** (commit 26dc2ae, about $5.30). Every mechanism worked: every code logged, typed hidden codes
learned 25.7-27.4 nats above unseen codes in every arm, best selection kept games 2.2 points above
average (random: 0.3). But skill collapsed. Score on 8 fixed day-0 worlds (day-0 agent: 18.0):

| Arm | Night 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| naive-best | 13.6 | 10.5 | 6.4 | 1.0 | 0.5 |
| naive-random | 7.3 | 1.6 | 2.3 | 1.3 | 0.6 |
| raw-best | 19.5 | 12.6 | 8.8 | 5.4 | 6.0 |
| raw-random | 16.6 | 9.4 | 6.1 | 6.5 | 5.4 |

Most games ended in death by nights 3-4. An earlier smoke run (28 Dec, before any Phase 2 code change)
showed the same decline, but nobody noticed: that check only tested the machinery.

**Fixes before pilot 2** (Amendment 11). The nightly training repeated place/sleep/make rows 5 times,
which the day-0 agent never had; day 1 was meant to be identical under every rule but its batch order
depended on the rule; the 2,738 vault-adjacent rows were removed from the rehearsal set; and half of every
batch became code-free teacher rehearsal.

**Pilot 2** (commit 48f35a8, stopped by hand after night 2, about $3.20). The mechanics passed, including
byte-identical day-1 adapters across rules. Skill did not hold:

| Arm | Night 1 | Night 2 |
|---|---:|---:|
| naive-best | 12.25 | 6.38 |
| naive-random | 10.25 | 7.38 |
| raw-best | 12.25 | 2.62 |
| raw-random | 10.25 | 11.25 |

Night 1 is identical within each selection by design: from Amendment 11, day-1 training is the same under
every rule (the runner checked that the day-1 adapters were byte-identical).

**Two more clues.** Night 1 lands anywhere from about 10 to 19.5 under tiny changes: two batch orders of
the same 8 games gave 13.6 and 19.5 in pilot 1; bf16 against fp32 gave 12.25 against 17.5 in pilot 2 (but
19.5 against 18.9 in pilot 1). And a diagnostic to separate "how hard each night pushes" from "what it
trains on" (Amendment 13: 250 batches a night, rehearsal only, and a lower learning rate) was registered
but not run.

---

## 5. Why it failed, as far as can be told

**Most likely the nightly recipe was the problem, not the question.** This is a diagnosis from the pilots
and the literature; the diagnostic registered to test it (Amendment 13) was not run. The day-0 agent was trained with batches of 8,
a 3% warm-up and a cosine decay to 5% of 2.5e-4. Each night instead started a fresh optimiser at a
constant 2e-4 with batches of 4, no warm-up, for 1,000 steps on 8 of the agent's own games, kept the last
step's weights, and carried them into the next night.

A literature review after pilot 2 found that published self-training recipes of this family mostly
**restart from the original model every round** on the accumulated filtered data (STaR; ReST^EM, which
does so "to minimize drift from the base model"; SWE-Gym), and those that continue from the previous
round use learning rates around 1e-6 with anchors such as a KL penalty or replay buffers (Iterative RPO,
WebRL). Without its replay buffer, WebRL's performance worsens over time. Fine-tuning outcomes are
known to swing widely with data order (Dodge et al. 2020), so an 8-game test cannot separate arms from
one training run.

**The process lesson.** The study searched the literature for whether its *question* was new, but not
for how practitioners *run* the procedure it studies. Two pilots and about $8.50 went into discovering a
known failure. Before building a procedure, check how it is normally done.

**Bugs found along the way, all before any confirmatory data** (each fixed and recorded in an
amendment): masked replay rows logged as code training (A9); day-0 and nightly baselines averaged over
different numbers of reference codes (A9); random selection reusing the same game picks across rules
(A9); a diluted fp32 parity check (A10); the oversampling mismatch and the rule-dependent day-1 batch order
(A11); the vault-adjacent rows (A11); and a power-simulation formula that let simulated replay gains grow
above their planting value (A12). Most were caught by external review (Gemini, reviews 1-11) or by mock
runs of the pod scripts.

---

## 6. What is still open

**H3 remains untested.** As of December 2026 no paper measures secret memorisation under reward-filtered
self-training, or compares best against random selection on memorisation. Closest: Chen et al.
2612.15112 (typed against on-screen secrets in GUI agents), Schwarzschild et al. 2610.20656 (canary
timing and context in fine-tuning), Chen, Yuan and Kairouz 2604.22191 (RL fine-tuning does not induce
verbatim canary memorisation), Zhang and Mireshghallah 2608.21727 (RL on facts raises extraction of
already-memorised personal data).

**But a plain H3 risks being read as expected.** Chen et al. show a model memorises a secret mainly when
it must produce it without seeing it. If best selection simply keeps games where the agent typed more
hidden secrets, "best memorises more" follows from their mechanism. A version worth running would test
something that mechanism does not predict, or matter in practice:
- **Per exposure:** for the same number of typed exposures, does selection change how much is memorised?
  (The design's dose models 1A-1C were built for this, but as exploratory analyses.)
- **Safety with a fix:** does the common keep-the-best-runs recipe amplify secret memorisation, and does
  masking secrets in replay (H2b) prevent it?

**If the study resumes**, the nightly training should follow the restart-each-round recipe (from the
day-0 agent, on all kept data so far plus teacher rehearsal, with warm-up and decay), be validated on more
than 8 test games and more than one training run, and pass a new pilot. The Phase 1 law was fitted at
constant learning rates, so a scheduled learning rate would make the frozen forecast test inapplicable;
that would be stated, not hidden.

---

## 7. What is in this repository

- `PREREG.md`: the preregistration and all 13 amendments, each committed before the runs it governed.
- `REPORT.md`: this report.
- `frozen/`: the Phase 1 law, its analysis output, and the two secondary fits.
- World and agent: `world.py`, `agent_task.py`, `solver.py`, `curate_data.py`, `dagger.py`, `train_bc.py`,
  `probes.py`, `eval_agent.py`, `report.py`, `canary_schedule.py`, `scoring.py`.
- Phase 1: `make_phase1_plan.py`, `pulse_chase.py`, `phase1.sh`, `fit_laws.py`, `make_synthetic_phase1.py`,
  `fit_secondary.py`, `phase1_range.py`.
- Phase 2 (never run past pilots): `night.py`, `agent_runner.sh`, `pilot_checks.py`, `h3_stats.py`,
  `h3_analysis.py`, `power_sim.py`, `predict_phase2.py`, `make_rehearsal.py`, `make_synthetic_pilot.py`,
  `diag_collapse.sh`.
- `results/`: the run outputs the numbers above come from (logs, scores, checks and plans for the gates,
  Phase 0, Phase 1 and both pilots; see `results/README.md`). Weights, training sets and full play logs
  were left out for size. No real personal data was ever trained on; every secret is synthetic.

**Compute spent** on the parts reported here: Phase 1 about $12, pilot 1 about $5.30, pilot 2 about
$3.20, analysis pods under $1 (RTX 4090 Secure at $0.89/hr; CPU pods at $0.06/hr). Earlier gate and Phase 0
runs are recorded in the amendments.

**Thanks** to Gemini for eleven rounds of design and code review that caught most of the bugs above.
Claude (Anthropic) co-designed and wrote much of the Phase 1 and Phase 2 code and the amendments; the
nightly-training recipe that failed was part of that work.
