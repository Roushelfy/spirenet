# Continuous C research: bounded execution handoff

**Status:** prospective design, training, and validation tasks; this documentation change launches no jobs and does not implement the new protocol.
**Updated:** 2026-12-04 (America/New_York).
**Branch:** `research/combat-macro-policy`.
**Reviewed trainer:** `998080cd80bb80ebea9f1351b167b39290423ccb`.

The canonical specification is [Continuous C improvement](https://github.com/Roushelfy/spire-advisor/blob/research/combat-macro-policy/docs/experiments/c-continuous-improvement-plan.md). This handoff pins [advisor revision `d20ac77`](https://github.com/Roushelfy/spire-advisor/blob/d20ac777c806dfe8bb51a5cfe007c115fbbe78cf/docs/experiments/c-continuous-improvement-plan.md). Record both that revision and the actual implementation SHA in every new registration. The [preceding V/U protocol](https://github.com/Roushelfy/spire-advisor/blob/5e7f892a3f7b1a575cfefb72ff0e58d2d9d95d5b/docs/experiments/c-validation-and-continuation-plan.md) is completed history.

## 1. Starting result and objective

The [completed V report](https://github.com/Roushelfy/spire-advisor/blob/b2061fa335789167b01b2709c51a8b5f02ac7882/docs/experiments/c-validation-result.md) has C 11,399/13,056 = 87.309% and A0 11,390/13,056 = 87.240%, with difference +0.069 pp and paired 95% interval [-0.590, +0.728]. Retain A0 as the validated deployment baseline.

The [completed U report](https://github.com/Roushelfy/spire-advisor/blob/b2061fa335789167b01b2709c51a8b5f02ac7882/docs/experiments/c-continuation-result.md) closes all nine exact 1M runs and 18,688 development games. C-CONT averaged 87.012%, C-UNFREEZE10 88.477%, and A1-CONT 87.370%. Their re-evaluated parents scored C 916/1,024 and A1 908/1,024. All nine endpoints stayed below their own parent. UNFREEZE10's +1.465 pp over C-CONT suggests reduced regression, not a new best C. Its screen means at 250k/500k/1M were 85.03%/88.67%/85.42%.

The new objective is to find and confirm a stronger C through a bounded research cycle. A 90% formal win rate is an aspiration. Do not claim a theoretical ceiling from a finite search or present the maximum development score as true win rate. A1 remains a fixed reference; no new A1 training is included.

| Role | Frozen initial identity |
|---|---|
| C-anchor / initial working parent | C-LR25-both / 52004 / 1M, SHA-256 `462b11ef53b633ec302d3d2b2f123c8566e360246a1d26ebbb53dd4f5517b3fd` |
| Validated incumbent | A0 S49 EMA / 41954, SHA-256 `7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686` |
| A1 reference | A1-LR25 / 42001 / 1M, SHA-256 `bec4928456936f76dd154125a7797ad92f3017cb0d8140d699f7aee38470c8d0` |

Keep these artifacts immutable. A working parent or candidate is a separate full checkpoint with its own provenance. Retain game v0.114.0, standard Ironclad A10, RESET 15131, public observations, no card bans, the original reward/GAE, legal candidates, full-run histories and EMA/greedy policy-only inference. Both C experts stay complete and independent. Completed V/U decisions, old G2 and old resource reserves remain unchanged.

## 2. D0: explain repeatability and pin the evaluator

Recover old/new raw outcomes and contracts for the fixed parents: old C 913 to new 916 and old A1 921 to new 908 on the named ranking panel. A changed complete source guard explains the cache rejection, not the outcome differences themselves. Do not assume a bug or a changed panel without evidence.

Join exact seed lists and hashes; compare EMA acting tensors, tokenizer/catalog/Host/game/flags, evaluator source, precision, backend, GPU/software, batching and action ordering. Use archived traces first, then a registered mix of changed-outcome and stable opened seeds to locate the first observation/action/Host divergence. At most **128 complete diagnostic games total**, counting all policy/config repetitions, are allocated. These intentionally selected cases do not estimate win rate.

Exit with an explained stable contract, or pause new scored work on unresolved identity/semantic differences. Characterize numerical variability if present; do not assert deterministic full-game replay without evidence. Preserve old reports if a genuine correction changes the new contract. Pin an independent evaluator/Host snapshot for the entire cycle while recording changing training implementations separately. If source guards currently couple them, add a new versioned binding rather than bypassing checks. Re-evaluate incompatible references within the budget.

## 3. D1: score the saved 500k policies

Freeze C-CONT and C-UNFREEZE10 at additional 500k for seeds 54001-54003, with their exact checkpoint and milestone receipts. Score all six on the existing opened 1,024 ranking seeds under D0's contract. The ceiling is **6,144 candidate games + 1,024 C-anchor reference games = 7,168**, using a compatible parent cache when available. No new training is needed.

Report every checkpoint, arm mean/worst seed, paired comparisons, and original screen curves. This is newly registered development evidence; it cannot rewrite U's fixed-1M failure or use opened V seeds as fresh confirmation. Select at most one D1 nominee by ranking wins, smaller training seed, then arm ID; ties retain C-anchor. A strict improvement can become a provisional working parent after identity checks. Otherwise use C-anchor. Freeze the common parent before round 1.

## 4. New round protocol and first matrix

Prepare a distinct mode such as the proposed `c_continuation_round_v1`. Do not mutate the semantics of the completed `fixed_nine_run_continuation_v1`. Each round has at most three arms, three paired new continuation seeds and exactly 1M new decisions per run: **at most 9M per round, 27M across three rounds**.

| Round 1 arm | Absolute base LR | Prefix schedule in both experts |
|---|---:|---|
| C-UNFREEZE10, matched control | 7.5e-6 | Frozen before 100k, then fully trainable |
| C-SUFFIX100 | 7.5e-6 | Frozen for all additional 1M decisions |
| C-UNFREEZE10-LR50 | 3.75e-6 | Same 100k schedule as the control |

Preserve other PPO/EMA/Adam/normalization/schedule/acting/filtering settings and the common parent. Teacher and kickstart stay off. Relative to each expert root, trainable suffixes are `blocks.6.*`, `blocks.7.*`, `out_norm.*`, `act_refs.*`, `act_ctx.*`, `act_score.*`, `val_dist.*`, and `aux_head.*`; all other parameters and relevant buffers are the prefix.

Use exact common stop/save/resume nodes **100k, 250k, 500k and 1M** in every arm. Score the last three. Proposed new seeds are 55001-55003, 55101-55103 and 55201-55203 across the three possible rounds, subject to collision checks and replacement before outcomes. These are new stochastic forks conditional on a selected parent, not independent retrainings of the entire architecture.

## 5. Required implementation changes and checks

The reviewed source already supports the old parameter-stage, partial EMA exclusion, exact-budget and one-time RNG behavior. The new matrix still requires concrete extensions:

1. **Explicit protocol fields.** Stop deriving architecture from arm position/name. The existing `SUITES = {C: ARMS[:2], A1: ARMS[2:]}` would send the third new C arm down A1's path. Drive seeds, parent roles, LR, schedules, stops, scored checkpoints and contrast names from the new registration; preserve old v1 analysis. Final-confirmation orchestration needs a new registration for the actual cycle nominee, incumbent, selection and reserve, rather than reusing old C-fixed/G2 identities.
2. **One-time LR migration.** `parent_info()` hard-checks 7.5e-6, `Learner.load()` checks PPO configuration and the supervisor rejects broad `allow_ppo_config_change`. Permit only the registered first-fork base-LR difference, retaining all other checks. Fully restore original Adam/EMA/counters, then compute rates from target absolute LR, inherited update age and group multipliers. Ordinary resume strictly matches the saved target config and never halves rates again. Do not use a transient KL-braked group rate as the base LR.
3. **Schedule-driven stages.** Current stages are applied at process start. An unfreeze point must coincide with a common registered stop, or all arms require an added common stop. C-SUFFIX100 stays frozen through every resume and final update. End-of-budget metadata must describe what actually happened, not a hypothetical later unfreeze.
4. **Legal descendant-parent forks.** Current fresh-parent handling rejects existing continuation metadata and hard-codes a 1M parent lineage. Accept a verified parent from a prior branch under a new registration; archive its metadata as provenance, preserve full states, and record actual parent lineage. A U 500k checkpoint has 1.5M lineage age. New local decisions start at zero; inherited learner counters and the parent's `initial_updates` remain unchanged.
5. **RNG and self-contained inputs.** First fork loads the parent, then initializes registered new actor/environment/Torch/PPO/filter streams once. Same-branch resume restores branch RNG. Record actual `run_start` and do not promise unsaved game-state restoration. Own copies of exclusion manifests must survive deletion of unrelated worktrees.
6. **Freeze invariants.** Frozen parameters have `grad=None`, unchanged Adam moments/steps, independently unchanged online/EMA tensors and relevant buffers. Suffixes and expert EMA clocks continue. Check all milestones for full-budget freezing. Unfreeze without resetting state or copying online into EMA.
7. **Later expert isolation, if selected.** A fully frozen expert still acts and provides values. Its optimizer/EMA/expert clock must not advance; handle frozen-only and mixed-mode batches safely. Extend per-expert masks and accepted-update logic rather than using a global prefix-freeze flag.

Use fixed real replay to check old UNFREEZE10 equivalence, C-SUFFIX100 invariance across all resumes, LR migration without repeated scaling, cross-round forks versus ordinary resume, correct lineage/budgets, and old-protocol compatibility. Add combat-only/macro-only/mixed tests only if whole-expert isolation is selected. All fixed replay checks share **at most one allocated GPU-hour inside the cycle cap**. New rollout probe allowance is zero.

## 6. Development evaluation and next-round decisions

Before cycle training, freeze disjoint screen/ranking panels for all three possible rounds (256/1,024 seeds each), a separate common nomination panel (1,024), and a sealed final reserve of at most 16,384. When generating them, exclude all known prior training/replay, opened development/diagnostic and prior-sealed seeds, and ensure every new panel/reserve is mutually disjoint. Exclude all evaluation seeds from cycle rollouts/replay and preserve historical exclusions. D0/D1 use opened panels only. Keep final outcomes sealed until the final protocol; changing training implementations cannot change the fixed evaluator contract silently.

Each completed run screens 250k, 500k and 1M. Select **one checkpoint per run** by screen wins, then earlier milestone, then hash, freezing all selections before ranking. Rank every selected policy, including controls and poor screen results: nine for three arms, or fewer only for a smaller matrix registered before outcomes. Unused slots do not authorize extra seeds, arms or rankings. Report full curves and all 1M collection costs. The new recipe estimand is **screen-selected policy performance with equal training budgets and selection opportunities**, not a fixed-1M endpoint effect. Do not retroactively apply it to U.

| Per-round allocation | Maximum games |
|---|---:|
| 3 arms × 3 seeds × 3 milestones × 256 screen | 6,912 |
| 3 arms × 3 seeds × 1 selected checkpoint × 1,024 ranking | 9,216 |
| Working parent and distinct C-anchor, each on both panels | 2,560 |
| **Maximum** | **18,688** |

Deduplicate identical references and accept only exact compatible caches. A0/A1 are not extra per-round reference allocations. New panels prevent direct comparison of raw percentages across rounds; use contemporaneous paired reference contrasts, then the common nomination panel. Do not pool rounds with different parents/recipes/panels as nine independent training seeds.

Publish all results and candidate-control/own-parent/anchor differences with descriptive continuation/game-seed resampling. Report unique applied rows separately from exposures, plus staleness, filtering, KL/parameter displacement and GPU-hours. A useful recipe signal is +0.5 pp mean selected-policy improvement over its parent, at least 2/3 positive own-parent seed differences, and positive mean versus control for an innovation. It guides replication, not formal proof.

Require three complete runs for a recipe claim and six for a paired two-recipe claim. Do not replace bad seeds, discard losses or selectively rerun a completed unfavorable result. At most one new nominee per round is chosen by ranking wins, smaller seed, then arm ID. Updating the working parent requires a score strictly above both current parent and C-anchor on this round's panel; otherwise use the stronger reference, retaining the current parent on an exact tie. Keep C-anchor immutable and record any return to it. An isolated candidate without a recipe signal is not evidence of stable improvement.

After each completed round, register the next common parent, control and at most two one-factor candidates before collecting outcomes. Allowed within-cycle choices are new-seed replication, freeze durations at common stop nodes, base LR within 1.875e-6–7.5e-6, and technically verified combat-only/macro-only learning. Use the evidence-driven decision table in the canonical plan. After two unhelpful rounds for a mechanism, retire that configuration family and use a remaining allowed diagnostic/replication round or close the cycle. No extra grids, teacher, new rewards, sampling curriculum, architecture sharing or search are implicitly authorized by unused budget.

## 7. Common nomination and sole final confirmation

Freeze the pool before opening its common panel: C-anchor, at most one D1 nominee, at most one nominee from each of three rounds, and the currently validated incumbent. Deduplicate; at most **six policies × 1,024 = 6,144 games**. Select a new C only if its score strictly exceeds both C-anchor and the validated incumbent. Tie-break eligible new candidates by wins, less cumulative lineage training, then hash; ties with references retain references. If no new candidate qualifies, skip confirmation. Do not re-test the unchanged old C to fill a slot.

The default final pair is the one frozen new C and the then-current validated incumbent, currently A0. No third C-anchor or A1 final arm is included. From this exact pair's common-panel joint outcomes, preregister bounded power: +1 pp planning alternative preserving the reference marginal; 20,000 simulations; lower 95% Monte Carlo Wilson power bound ≥80%; N in multiples of 256, at least 4,096 and any larger conservative analytic start, at most **16,384**. Verify the planning approximation against the final test. Exact N is not known yet.

Freeze N, reserve prefix, checkpoint/source/runtime identities, fixed RNGs, retries and compute before outcomes. The final test uses 100,000 paired bootstrap replicates and `inverted_cdf`; require the two-sided 95% difference interval's lower bound >0. Preserve losses/caps and retry only unresolved infrastructure cases. Missing rows mean incomplete results. No appended seeds, switched candidate or second test after looking. If required power or compute cannot fit, defer.

This cycle has **at most one final test after all development**. There is no automatic next cycle that resets the testing count; a future programme extension must register cumulative error control, such as a fixed test count with allocated familywise alpha or an alpha-spending schedule. Successful confirmation supports this fixed policy under its contract; apply inference-integration checks before deployment. Otherwise retain the validated incumbent and close the cycle with the full evidence.

## 8. Compute ledger, autonomous transitions and immediate work

| Whole-cycle item | Ceiling |
|---|---:|
| New scored training | 27M decisions, at most three 9M rounds |
| D0 + D1 + three round evaluations + nomination | 128 + 7,168 + 56,064 + 6,144 = **69,504 games** |
| Sole final confirmation | At most **32,768 games** |
| All new evaluation games | At most **102,272** |
| Rollout probes | **0** |
| All compute | **100 allocated GPU-hours / 800 allocated CPU-hours**, including replay, analysis, failed starts and retries |
| Concurrency | **32 account-wide queued + running rtx-mid GPU requests**, including other work |

These are prospective planning limits, not jobs already launched or guaranteed runtime. Before each phase, freeze numeric wall/GPU/CPU limits from actual slow-task rates with 25% contingency inside the whole-cycle cap. The single-GPU-hour replay allowance is included. Keep completed actual usage plus pending/active maximum reservations, the proposed phase and retry headroom within the ceilings. Reserve nomination/final-confirmation capacity before admitting optional later rounds. Do not start an unaffordable balanced round or truncate it based on observed performance.

Within this plan, the executing cluster agent may advance after a completed stage and recorded decision without waiting for a user response for each ordinary registered choice. It must pause on identity, illegal-action, non-finite, state/RNG/freeze, accounting or resource failures. No fourth round, unbudgeted arm, repeated final test, permission expansion or automatic ceiling increase is allowed. Closing with unused budget is valid. Prior experiments and unused old reserves stay separate.

Use `runs/c-continuous/<cycle-id>/` with diagnostics, midpoint, rounds/01–03, nomination and confirmation namespaces. Publish accessible small per-seed/curve/selection tables beside hashes, exact plan/code identities, lineage and cost ledgers, and a status update after each stage. Recover the evidence from `/mnt/data/zhaofeng/projects/workspace/spire-advisor-combat-macro-policy/`; hashes and inaccessible paths alone are not independent reproduction.

**Execute next when this cycle is launched:** register the bounded cycle and panel exclusions; recover old/new parent outcomes and all six 500k checkpoints; complete D0 then D1. Implement and verify the new protocol concurrently. Start round 1 only after D0 exit, common-parent registration, targeted validation and compute reservation checks. Proceed through at most three rounds, one common nomination and one optional final confirmation; publish a complete closeout. This commit provides the plan only.
