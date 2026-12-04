# Fixed C validation and C/A1 continuation

**Status.** Both studies are complete.

- The fixed evaluation compared C-fixed and A0 over 13,056 new seed pairs. C recorded 87.309% versus A0's 87.240%, with a paired difference of +0.069 percentage points and a 95% interval of −0.590 to +0.728 points. A0 remains the validated deployment baseline. [Formal validation report](https://github.com/Roushelfy/spire-advisor/blob/b2061fa335789167b01b2709c51a8b5f02ac7882/docs/experiments/c-validation-result.md)
- The continuation comparison completed all nine exact 1M-decision runs and 18,688 development games. Staged C unfreezing averaged +1.465 percentage points over ordinary C continuation, with a 95% descriptive paired interval of −0.195 to +3.125 points. Both research routes retained their parents. The observed account-wide RTX Mid peak was 32 requested GPUs. [Continuation report](https://github.com/Roushelfy/spire-advisor/blob/b2061fa335789167b01b2709c51a8b5f02ac7882/docs/experiments/c-continuation-result.md)

**Updated:** 2026-12-04 (America/New_York).
**Branch:** `research/combat-macro-policy`.
**Reviewed implementation:** `6cddb03a038797210513ceb3b89489d5d7f576c3`.

The canonical plan is **[Validate the current C policy and compare C/A1 continuation](https://github.com/Roushelfy/spire-advisor/blob/research/combat-macro-policy/docs/experiments/c-validation-and-continuation-plan.md)**. The immutable snapshot accompanying this handoff is [advisor commit `5e7f892`](https://github.com/Roushelfy/spire-advisor/blob/5e7f892a3f7b1a575cfefb72ff0e58d2d9d95d5b/docs/experiments/c-validation-and-continuation-plan.md). Record that plan revision and the actual implementation SHA in each new protocol.

The [preceding C study](https://github.com/Roushelfy/spire-advisor/blob/15aa4a19254f58f7dd3a267b8e3d4ecbad103965/docs/experiments/c-specialist-status.md) is complete: C-LR25-both averaged 87.71% versus C-ref 85.74% across five development training seeds. The selected C won 913/1,024; A0 won 887 and A1-fixed 921. The old G2 condition did not pass, so it opened zero fresh confirmation games. The 0.05 A0 teacher follow-up was inconclusive. Preserve these results and the old gate record.

The new decision is to prioritize **V: fixed current C versus A0 confirmation**, while preparing **U: C-CONT, C-UNFREEZE10, and A1-CONT**. Preserve the existing 6M C allocation and add 3M for A1, for 9M scored decisions. The two C arms retain two complete independent actors; A1 retains its original single model. V is a prospective amendment with a new study identity, not a claim that the old G2 passed. U uses separate copies and cannot change V's frozen candidate or either parent reference. C remains the main research line; the final deployment objective is validated complete-run win rate across eligible policies.

The prior [A1 confirmation](https://github.com/Roushelfy/spire-advisor/blob/4fdf280dfe8bade469c3cb5a6f66936c18c500d3/docs/experiments/winrate-confirmation.md) found 86.61% versus A0's 86.78% on 13,312 fresh paired seeds, with difference -0.17 pp and 95% paired interval [-0.82, +0.48]. Its five-seed 1M-to-2M development mean gain was +0.00 pp. This supports a bounded A1 continuation check; it does not establish that the route is exhausted or that more training must improve it. A1's current opened-panel score is not a fresh superiority claim over C.

## 1. V0: recover and lock the exact policies

| Role | Identity and SHA-256 |
|---|---|
| C-fixed / parent of the two C arms | C-LR25-both, seed 52004, 1M, EMA/greedy; `462b11ef53b633ec302d3d2b2f123c8566e360246a1d26ebbb53dd4f5517b3fd` |
| A0 | S49 Ironclad EMA, version 41954; `7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686` |
| A1-fixed / A1-CONT parent and U reference | A1-LR25, seed 42001, 1M, EMA/greedy; `bec4928456936f76dd154125a7797ad92f3017cb0d8140d699f7aee38470c8d0` |

Hash-check the artifacts and materialize C-fixed/A0's raw paired development rows, panel/selection/runtime receipts, and old deferred-G2 identity. U needs both parents' full online/EMA/Adam/counters/normalization/RNG states and resolved configurations. If inference used an EMA export, hash it separately and verify tensor correspondence rather than assuming it contains training state. A1-fixed and C-fixed stay immutable; trainable copies use new paths and identities. Missing A1 optimizer or clock state blocks that arm rather than authorizing an EMA-only reinitialization.

Retain game v0.114.0, standard Ironclad A10, no card bans, RESET 15131, public observations, pinned Host/tokenizer/catalog/vocabulary, rules, and policy-only EMA/greedy inference. Publish readable small manifests and paired tables alongside hashes.

## 2. V1: register a bounded two-policy confirmation

The default policies are **C-fixed and A0**. Freeze the exact challenger; do not use the five-seed average or select another checkpoint during evaluation. A1-fixed is optional descriptive secondary evidence in V, with identity/rules/cost registered before any new outcomes. This is separate from U's required A1-CONT arm and does not gate the primary result. Even with A1-fixed, primary statistics use only `[C-fixed, A0]`; a three-column `passes_all` would incorrectly restore the old A1 condition. Never substitute an A1-CONT or C continuation checkpoint during V.

Compute N from **current 52004/1M versus A0** paired development outcomes. Do not reuse C2's 14,080-seed three-policy preflight.

| Field | Contract |
|---|---|
| Planning effect | C win probability = A0 + 0.01; current two-column `alternative()` rule, preserving A0's marginal |
| Power | 20,000 simulations per examined N; fixed RNG; lower 95% Monte Carlo Wilson bound at least 80% |
| N grid/cap | Multiples of 256, at or above 4,096 and any larger analytic starting estimate; hard maximum 16,384 |
| Scored games | `2N`, at most 32,768 |
| Final statistic | 100,000 paired bootstrap replicates, fixed RNG, `inverted_cdf` quantiles |
| Primary success | C minus A0 two-sided 95% interval lower bound strictly greater than zero |

The exact N remains to be calculated. Verify the planning proxy against the finite bootstrap rule on the new pair, recording numerical tolerance/results. If the cap cannot meet the power target, resize prospectively or defer; do not silently expand the panel.

**Existing capability:** `winrate_confirmation.py` already accepts two or three policy columns. **Required adaptation:** `winrate_final.py` registration/orchestration is coupled to the old broad-study P2/P3/P4/R-star/P5 records and uses an unbounded planner option. Add a distinct fixed-policy-pair protocol adapter that preserves old studies and enforces the new identities, gates, exclusions and finite budgets. Do not disable old checks or forge their selection records.

Freeze a fresh panel disjoint from all training/replay, opened evaluation/diagnostic, and prior sealed seeds. Before any U rollout, add V's panel to U's exclusions. Reuse shard identity/receipt/missing-only retry mechanisms. Bind protocol, panel, source, checkpoint, job-grid and runtime hashes. V files must not point to mutable U `latest.pt` outputs.

A launch/pairing smoke may use at most 64 opened diagnostic games in total; it cannot change the chosen policy. Register N, analysis, compute caps, retries and all identities before scored jobs. Adding A1 costs another N games and requires an explicit allocation and secondary-analysis contract.

## 3. V2: evaluate and apply the fixed decision

Preserve all completed losses, invalid-action failures and decision/turn caps under the registered denominator. Retry only unresolved infrastructure outcomes with the same task identity. Count retries and failed launches in compute. If outcomes remain missing, report incomplete confirmation; do not drop them, replace seeds, switch checkpoints, or append N after inspecting results.

- Lower bound greater than zero: confirm this exact C improves on A0; promote it to the validated strategy baseline after applicable inference integration checks.
- Interval includes zero: report uncertainty and keep A0 deployed while C research continues.
- Upper bound less than zero: retain A0 and diagnose paired failures.

This is a fixed-policy claim, not proof of superiority to A1 or of an average training-method effect. Once opened, V's seeds cannot confirm a later tuned candidate and remain excluded from training/replay.

## 4. U0: prepare C stages and native A1 continuation

The scored comparison is **3 arms x 3 new continuation seeds x 1M additional decisions = 9M**, comprising C 6M plus A1 3M. The two C arms restore the same full C parent and retain its LR `7.5e-6`, global KL/clipping, reward/GAE, EMA/acting, confidence thinning, auxiliary coefficients, and inherited schedule/counter ages. Their only treatment difference is the initial parameter-training schedule.

| Arm | First 100k new decisions | Remaining 900k |
|---|---|---|
| C-CONT | All parameters train | All parameters train |
| C-UNFREEZE10 | Only the specified final blocks/heads of each independent expert train | All parameters train |
| A1-CONT | All original single-model parameters train | All parameters train |

A1-CONT restores its own selected A1-LR25 full checkpoint and resolved low-LR recipe. Preserve its online/EMA/Adam, return moments, LR/shaping age, learner counters, and actual single `ema_steps`. Record the resolved LR rather than overwriting it with C's value. Keep the native `SpireNet`, one AdamW, and ordinary single-model EMA; do not add expert routing, expert clocks, specialist LR controls, teacher losses, or a freezing treatment. Verify that saved EMA age exists rather than silently using a legacy fallback. Common diagnostic/receipt code must support the `shared` parameter partition and cannot require `experts.*`, `accepted_experts`, or expert-clock histories.

Check A1's recorded learner backend: current per-update milestone diagnostics require eager execution. If a backend change is necessary, register and verify it before scoring; do not silently change the recipe. The original single-model continuation path already exists. New common fork/boundary/receipt features must preserve its unchanged-update behavior.

Match the new environment-decision budget, game/observation/objective contract, seed-to-stream rules, and evaluation opportunities across all arms. Record inherited recipe differences, effective rows/exposures/staleness and actual GPU cost. A1 and C have different selected parents and prior histories, so cross-route results estimate practical continuation performance, not a causal architecture effect.

For C-UNFREEZE10 only, the allowlist relative to each `experts.combat.` / `experts.macro.` root is `blocks.6.*`, `blocks.7.*`, `out_norm.*`, `act_refs.*`, `act_ctx.*`, `act_score.*`, `val_dist.*`, and `aux_head.*`. Freeze all remaining existing parameters, including embeddings, inputs, conditioning and mechanism modules. Do not add a new scalar value head or share the experts' early layers. Export and hash the actual complete parameter/buffer manifest. C-CONT and A1-CONT remain fully trainable.

For the C freezing treatment, construct and load the full optimizer before the mask. Keep parameter groups/order and existing per-parameter Adam moments/steps. Frozen parameters have `requires_grad=False` and `grad=None`; do not rebuild groups or simulate freezing with LR=0. Add parameter-level EMA masking: frozen online and EMA tensors each retain their own values, while active suffixes and expert EMA clocks advance. Unfreeze without resetting moments, copying online into EMA, or restarting clocks/schedules. Check mutable and nonpersistent buffers. Keep both all-trainable controls on their original optimizer/EMA update paths.

The first implementation uses the same exact internal 100k stop/finalize/save/resume in all three arms; only C-UNFREEZE10 changes its training scope. C-CONT and A1-CONT remain fully trainable. This boundary is not scored. Save the appropriate single-model or paired checkpoint, match actor restart effects and account for queued/dropped rows. Measure 100k by this branch's new generated decisions, not parent age or accepted learner rows.

Keep inherited learner counters separate from new-directory generated decisions; never copy the parent's `train_state.json`. Every milestone uses its own arm's same parent `initial_updates`: C's offset for the two C arms and A1's offset for A1-CONT. Do not force their counters or EMA ages to match. Add architecture/parent identity and stage metadata (`stage_for_next_update`, local decisions, boundary identity, parameter-manifest hash, and fork-initialization flag) bound to the checkpoint and run-state receipt. A1's stage is always `full` and must not trigger C's mask handler or fabricated expert state. Reapply actual masks before training after resume; ordinary `state_dict` does not preserve `requires_grad`.

On first branch creation, restore the appropriate parent then initialize the registered new environment/actor, learner/shuffle, and confidence-filter RNG streams. Match assignment rules across arms per replicate and distinguish the three seeds. These are three new stochastic continuation forks of each selected parent, not independent S49-to-parent retrainings. Ordinary branch resume restores that branch's learner RNG and never repeats fork reseeding. Current actor/game state is not seamlessly restored; preserve and record its `run_start` restart semantics.

The existing code supports whole-expert accepted updates and local-budget milestones. Parameter stages, partial EMA exclusion, persistent stage state and the one-time branch RNG contract still require implementation. Verify only the concrete risks with fixed real replay: freezing-off equivalence, frozen tensors/Adam/EMA/buffers unchanged with existing momentum, correct unfreezing, and deterministic learner resume across the boundary. Add A1's exact single-model restore, ordinary-update parity, single EMA clock/RNG preservation at the common restart, and immutable-reference checks.

Optional C probes retain the separate aggregate 65,536-decision ceiling, one 32,768-decision probe per C arm including failed attempts. A1 uses compatible existing timing evidence and zero-environment restore/replay checks by default; any extra A1 rollout probe needs its own recorded allowance before collection. No full historical reproduction is required.

## 5. U1-U2: nine exact runs and fixed-endpoint comparisons

Proposed seeds are 54001-54003 in all three arms; check manifests and register replacements before launch. Each of nine runs generates 1M additional decisions. Save and screen additional 250k, 500k, and 1M checkpoints. Both parents were selected at 1M, so each endpoint is approximately 2M along its own lineage.

The primary C exploratory comparison remains **C-UNFREEZE10 versus C-CONT at the fixed additional 1M endpoint**, over three matched continuation seeds. Add each arm versus its own frozen parent and each C arm versus A1-CONT as descriptive practical comparisons. Rank every valid endpoint regardless of earlier screening order. Early checkpoints show curves and cannot replace the primary endpoint or get undeclared ranking opportunities.

| Development allocation | Games |
|---|---:|
| 3 arms x 3 seeds x 3 milestones x 256 screen | 6,912 |
| 3 arms x 3 seeds x 1 fixed endpoint x 1,024 ranking | 9,216 |
| C-fixed once on both panels, cache eligible | 1,280 |
| A1-fixed once on both panels, cache eligible | 1,280 |
| **Maximum / with both valid parent caches / with one** | **18,688 / 16,128 / 17,408** |

Reuse the existing disjoint opened panels, excluded from V and training. Validate cache checkpoint/panel/Host/source/inference identity. A1 adds 2,304 screen plus 3,072 ranking games, totaling 5,376 candidate evaluations; its parent adds up to 1,280 more if cache is invalid. Extra references or early-checkpoint ranking require a separate allocation.

Report all seed outcomes, C-UNFREEZE10 minus C-CONT, each arm minus its own parent, and both C/A1 contrasts, with descriptive paired continuation/game-seed resampling. Common game seeds do not multiply independent scenario counts, and three forks do not replicate parent selection. Show new decisions, effective training exposures/filtering and GPU-hour curves.

Completeness is contrast-specific: six C endpoints for the primary C comparison, six involved endpoints for each C/A1 contrast, and three endpoints plus its parent reference for an own-parent comparison. All nine endpoints are required for the complete wave summary and cross-route nomination. A1 being incomplete does not block valid complete C analysis. For an incomplete contrast, publish partial evidence descriptively and do not claim its advancement rule passed. Never replace seeds, alter denominators, or selectively rerun completed unfavorable results.

C-UNFREEZE10 retains its development targets: +0.5 pp mean endpoint improvement over C-fixed, positive mean versus C-CONT, and positive treatment differences in at least two of three seeds. For A1-CONT and C-CONT, the continuation target is +0.5 pp mean over their own parent, with positive parent differences in at least two of three seeds. These guide further replication, not proof from three forks. No extra replicas, longer runs, or broad A1 sweep are automatically funded.

Maintain separate best-C and best-A1 research checkpoints. Within each route, order endpoints by ranking wins, then smaller training seed, then fixed arm ID. Replace that route's parent only on a strictly higher same-panel score; ties retain parent. A1 does not consume a C experiment slot. Losing less than C-CONT while staying below C-fixed is not a new best C.

After the complete wave, report the strongest development candidate across routes with the same fixed ordering, retaining the then-current incumbent on a score tie when it is in the evaluated pool. This only nominates a future protocol; it does not change deployment. Expand A1 work if continuation gains replicate; if it stalls while C improves, keep most resources on C. Promising C improvements may later receive bounded A1 ablations. Final deployment is decided by validated win rate.

A future U candidate needs another fresh confirmation, compared with the then-current validated/deployed incumbent. If V has promoted C-fixed, beating old A0 alone is insufficient to replace C-fixed.

## 6. Allocation, artifacts, and immediate order

V allows at most 32,768 scored games plus 64 opened diagnostic smoke games. U allows 9M scored decisions plus at most 65,536 unscored C probe decisions, totaling at most 9,065,536 new decisions, and at most 18,688 development games (16,128 with both valid parent caches; 17,408 with one). These are new allocations; preserve the closed prior study and its remaining 106,784 decisions. A1-CONT does not add an A1 evaluation arm to V.

Before launch, freeze numeric GPU/CPU/wall caps from actual hardware and compatible measured rates. Budget V at the slower policy rate; sum U's arm-specific training/evaluation estimates, using conservative compatible rates where needed. Add 25% contingency including ordinary retries. Include all evaluations, common restarts, failed launches, probes and audits. The 50% increase in scored decisions is not an assumed 50% increase in GPU cost. Keep total concurrent V/U work within the recorded account-wide 32-GPU ceiling, considering other active tasks. V is the first scored priority; U engineering can proceed in parallel.

Use a new root such as `runs/c-validation-continuation/<study-id>/` with independent `validation/` and `continuation/` evidence. Publish accessible small manifests and summaries with exact plan/code/checkpoint hashes. Keep formal V outcomes, exploratory U outcomes, and power simulations distinct.

The original execution order was to recover the frozen policy identities and register V, then verify the C and A1 continuation paths before releasing the nine registered U runs. The linked reports record the actual implementation revisions, environment identities, allocation receipts, and study decisions.
