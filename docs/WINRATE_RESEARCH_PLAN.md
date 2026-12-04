# Current C plan: fixed-policy validation and staged continuation

**Status:** proposed next tasks; this documentation commit does not launch jobs or implement the new stage/registration interfaces.
**Updated:** 2026-12-04 (America/New_York).
**Branch:** `research/combat-macro-policy`.
**Reviewed implementation:** `6cddb03a038797210513ceb3b89489d5d7f576c3`.

The canonical plan is **[Validate the current C policy and improve continuation training](https://github.com/Roushelfy/spire-advisor/blob/research/combat-macro-policy/docs/experiments/c-validation-and-continuation-plan.md)**. The immutable snapshot accompanying this handoff is [advisor commit `4fdf280`](https://github.com/Roushelfy/spire-advisor/blob/4fdf280dfe8bade469c3cb5a6f66936c18c500d3/docs/experiments/c-validation-and-continuation-plan.md). Record that plan revision and the actual implementation SHA in each new protocol.

The [preceding C study](https://github.com/Roushelfy/spire-advisor/blob/15aa4a19254f58f7dd3a267b8e3d4ecbad103965/docs/experiments/c-specialist-status.md) is complete: C-LR25-both averaged 87.71% versus C-ref 85.74% across five development training seeds. The selected C won 913/1,024; A0 won 887 and A1-fixed 921. The old G2 condition did not pass, so it opened zero fresh confirmation games. The 0.05 A0 teacher follow-up was inconclusive. Preserve these results and the old gate record.

The new decision is to prioritize **V: fixed current C versus A0 confirmation**, while preparing **U: ordinary continuation versus C-UNFREEZE10**. Both preserve two complete independent actors. V is a prospective amendment with a new study identity, not a claim that the old G2 passed. U uses separate copies and cannot change V's frozen candidate.

## 1. V0: recover and lock the exact policies

| Role | Identity and SHA-256 |
|---|---|
| C-fixed / U parent | C-LR25-both, seed 52004, 1M, EMA/greedy; `462b11ef53b633ec302d3d2b2f123c8566e360246a1d26ebbb53dd4f5517b3fd` |
| A0 | S49 Ironclad EMA, version 41954; `7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686` |

Hash-check the artifacts and materialize their raw paired development rows, panel/selection/runtime receipts, and old deferred-G2 identity. U needs the full parent online/EMA/Adam/counters/normalization/RNG state. If inference used an EMA export, hash it separately and verify tensor correspondence rather than assuming it contains training state.

Retain game v0.114.0, standard Ironclad A10, no card bans, RESET 15131, public observations, pinned Host/tokenizer/catalog/vocabulary, rules, and policy-only EMA/greedy inference. Publish readable small manifests and paired tables alongside hashes.

## 2. V1: register a bounded two-policy confirmation

The default policies are **C-fixed and A0**. Freeze the exact challenger; do not use the five-seed average or select another checkpoint during evaluation. A1 is optional descriptive secondary evidence, with identity/rules/cost registered before any new outcomes. It does not gate the primary result. Even with A1, primary statistics use only `[C-fixed, A0]`; a three-column `passes_all` would incorrectly restore the old A1 condition.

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

## 4. U0: implement stage freezing before scored training

The scored comparison is **2 arms x 3 new training seeds x 1M additional decisions = 6M**. Both arms restore the same full C parent and retain its LR `7.5e-6`, global KL/clipping, reward/GAE, EMA/acting, confidence thinning, auxiliary coefficients, and inherited schedule/counter ages.

| Arm | First 100k new decisions | Remaining 900k |
|---|---|---|
| C-CONT | All parameters train | All parameters train |
| C-UNFREEZE10 | Only the specified final blocks/heads of each independent expert train | All parameters train |

The allowlist relative to each `experts.combat.` / `experts.macro.` root is `blocks.6.*`, `blocks.7.*`, `out_norm.*`, `act_refs.*`, `act_ctx.*`, `act_score.*`, `val_dist.*`, and `aux_head.*`. Freeze all remaining existing parameters, including embeddings, inputs, conditioning and mechanism modules. Do not add a new scalar value head or share the experts' early layers. Export and hash the actual complete parameter/buffer manifest.

Construct and load the full optimizer before the mask. Keep parameter groups/order and existing per-parameter Adam moments/steps. Frozen parameters have `requires_grad=False` and `grad=None`; do not rebuild groups or simulate freezing with LR=0. Add parameter-level EMA masking: frozen online and EMA tensors each retain their own values, while active suffixes and expert EMA clocks advance. Unfreeze without resetting moments, copying online into EMA, or restarting clocks/schedules. Check mutable and nonpersistent buffers.

The first implementation uses the same exact internal 100k stop/finalize/save/resume in both arms; only the candidate changes to full training. It is not scored. Match actor restart effects and account for queued/dropped rows. Measure 100k by this branch's new generated decisions, not parent age or accepted learner rows.

Keep inherited learner counters separate from new-directory generated decisions; never copy the parent's `train_state.json`. Every milestone uses the same parent `initial_updates`. Add stage metadata (`stage_for_next_update`, local decisions, boundary identity, parameter-manifest hash, and fork-initialization flag) bound to the learner checkpoint and run-state receipt. Reapply masks before training after resume; ordinary `state_dict` does not preserve `requires_grad`.

On first branch creation, restore parent then initialize the registered new environment/actor, learner/shuffle, and confidence-filter RNG streams. Match them across arms per replicate and distinguish the three seeds. Ordinary branch resume restores that branch's learner RNG and never repeats fork reseeding. Current actor/game state is not seamlessly restored; preserve and record its `run_start` restart semantics.

The existing code supports whole-expert accepted updates and local-budget milestones. Parameter stages, partial EMA exclusion, persistent stage state and the one-time branch RNG contract still require implementation. Verify only the concrete risks with fixed real replay: freezing-off equivalence, frozen tensors/Adam/EMA/buffers unchanged with existing momentum, correct unfreezing, and deterministic learner resume across the boundary. Optional unscored probes have a separate aggregate 65,536-decision ceiling; no full historical reproduction is required.

## 5. U1-U2: six exact runs and a fixed-endpoint comparison

Proposed seeds are 54001-54003; check manifests and register replacements before launch. Each run generates 1M additional decisions. Save and screen additional 250k, 500k, and 1M checkpoints. These are relative to the parent, so the endpoint is approximately 2M along its lineage.

The primary exploratory comparison is **UNFREEZE10 versus C-CONT at the fixed additional 1M endpoint**, over three matched seeds. Rank every valid endpoint regardless of earlier screening order. Early checkpoints show curves and cannot replace the primary endpoint or get undeclared ranking opportunities.

| Development allocation | Games |
|---|---:|
| 2 arms x 3 seeds x 3 milestones x 256 screen | 4,608 |
| 2 arms x 3 seeds x 1 fixed endpoint x 1,024 ranking | 6,144 |
| Frozen parent once on both panels, cache eligible | 1,280 |
| **Maximum / with complete valid parent cache** | **12,032 / 10,752** |

Reuse the existing disjoint opened panels, excluded from V and training. Validate cache checkpoint/panel/Host/source/inference identity. Extra references or early-checkpoint ranking require a separate allocation.

Report all seed outcomes, treatment minus ordinary continuation, and both arms minus parent, with descriptive paired training/game-seed resampling. Require all six exact endpoints for the registered three-seed comparison and advancement decision. If a pair stays incomplete, publish descriptive partial evidence; do not replace seeds or selectively rerun completed unfavorable results.

The development target is +0.5 pp mean endpoint improvement over parent, positive mean versus C-CONT, and positive treatment differences in at least two of three seeds. These guide additional replication, not a claim of proof from three seeds. No extra replicas are automatically funded. Retain the research parent unless an evaluated endpoint improves its same-panel score; ties retain parent. Ordinary continuation can itself win. Losing less than the control while staying below parent is not a new best policy.

A future U candidate needs another fresh confirmation, compared with the then-current validated/deployed incumbent. If V has promoted C-fixed, beating old A0 alone is insufficient to replace C-fixed.

## 6. Allocation, artifacts, and immediate order

V allows at most 32,768 scored games plus 64 opened diagnostic smoke games. U allows 6M scored decisions plus at most 65,536 unscored probe decisions, and at most 12,032 development games. These are new allocations; preserve the closed prior study and its remaining 106,784 decisions.

Before launch, freeze numeric GPU/CPU/wall caps from actual hardware and the slower eligible policy/arm rate, with 25% contingency including ordinary retries. Include all evaluations, stage restarts, failed launches, probes and audits. Keep total concurrent V/U work within the recorded account-wide 32-GPU ceiling, considering other active tasks. V is the first scored priority; U engineering can proceed in parallel.

Use a new root such as `runs/c-validation-continuation/<study-id>/` with independent `validation/` and `continuation/` evidence. Publish accessible small manifests and summaries with exact plan/code/checkpoint hashes. Keep formal V outcomes, exploratory U outcomes, and power simulations distinct.

**Execute next:** recover C-fixed/A0 identities and paired development rows; register the new bounded two-policy confirmation; implement U stage contracts concurrently; after their targeted validation, run the six registered continuation branches. This commit supplies the plan only.
