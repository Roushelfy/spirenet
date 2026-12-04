# C-focused win-rate research: execution handoff

**Status:** proposed next phase; this documentation change does not implement features or launch jobs.
**Updated:** 2026-12-04 (America/New_York).
**Branch:** `research/combat-macro-policy`.
**Reviewed implementation:** `aa669da36b01fd9918cde0a29960aae321cbe5c6`.

The authoritative plan is **[C-focused research: improve the independent combat/macro pair](https://github.com/Roushelfy/spire-advisor/blob/research/combat-macro-policy/docs/experiments/c-specialist-improvement-plan.md)**. Its immutable snapshot for this handoff is [advisor commit `c94691e`](https://github.com/Roushelfy/spire-advisor/blob/c94691e27893faef3cc8a004540dcd6696b3917d/docs/experiments/c-specialist-improvement-plan.md). Record that plan revision and the actual implementation SHA in each study.

## Research decision and starting point

Following the user's direction, keep **C: two complete, independent combat and macro actors** as the main route. All new innovation, replication, and challenger slots belong to C. A0 and the previously selected A1-LR25 are frozen references; a stronger A1 development score does not take a C slot. Failure retires a recipe rather than automatically ending C research.

Maintain separate deployment and research incumbents: A0 stays deployed until fresh confirmation supports C, while the best development-selected C pair advances the research. Complete-run wins are the objective. Damage, potion use, growth, KL, and value calibration explain behavior but do not replace the outcome.

The [completed broad confirmation](https://github.com/Roushelfy/spire-advisor/blob/80db2d262e6d38ad2cfa3df06a01713b7e6ac829/docs/experiments/winrate-confirmation.md) reported A0 86.78% and A1-LR25 86.61% on 13,312 seeds; the paired -0.17 pp interval included zero. The [broad screen](https://github.com/Roushelfy/spire-advisor/blob/80db2d262e6d38ad2cfa3df06a01713b7e6ac829/docs/experiments/winrate-screening.md) only tested C-ref and combat-only half LR, then advanced single-model recipes. Half-LR C already has negative, uncertain evidence; do not relabel it as an untried remedy.

The [previous general plan](https://github.com/Roushelfy/spire-advisor/blob/80db2d262e6d38ad2cfa3df06a01713b7e6ac829/docs/experiments/winrate-improvement-plan.md) is historical. The new C plan replaces its cross-architecture selection and C-route stopping rules. Preserve all results. Opened panels, including the 3,356-seed and 13,312-seed tests, remain excluded from training/replay and future fresh confirmation.

## 1. W0: identities, diagnostics, and preflight

Recover executed C-ref settings and checkpoint metadata from the project data store, not just the release JSON. Freeze S49 A0, A1-LR25 seed 42001 at 1M, and one C-legacy checkpoint selected from archived development only. Record hashes, source, Host/game/tokenizer/catalog, flags, rules, actor/learner configuration, and RNG streams. Reuse existing parity/resume evidence where unaffected rather than repeating all historical games.

The mode loss ledger uses integer indices in `py/spire/mode_diagnostics.py`. `weighted_loss_sums` covers completed backward passes and `applied_weighted_loss_sums` covers the passes included in successful optimizer steps. Each logged row uses the original whole-minibatch denominator. Both fields contain seven scalars per mode: policy, value, win, floors, HP, removal, and entropy bonus. The optimizer subtracts the reported entropy bonus. Uniform cross-entropy is outside the ledger. Teacher and privileged-critic loss paths are unsupported in this diagnostic mode.

Historical `weighted_loss_sums` emitted by the Boolean-indexing implementation are invalid. The defect was in the detached ledger, so recorded win counts and PPO gradients remain usable. The regression tests cover unequal combat/macro contributions, single-mode minibatches, repeated backward exposures, skipped steps, and the sum across modes. C0 also requires a deterministic fixed replay with logging on and off that yields identical model, Adam, and EMA updates.

Complete the ledger for unique generated/accepted rows, filtering/stale drops, unique/repeated backward and applied exposure, expert optimizer/EMA steps, actual LR, KL/ratio/clip fraction, gradient norms, and displacement. Pair-version lag and expert-clock lag are separate. Empty denominators are unobserved, not zero. Compare online runs by environment-decision budget and disclose unequal learned data or compute.

**Deliverables:** resolved reference/config manifests, `diagnostics/historical-field-validity.json`, `diagnostics/mode-telemetry-schema.json`, `py/tests/test_mode_diagnostics.py`, short C throughput results, and numeric phase GPU/CPU/wall caps.

## 2. W1: isolated C optimizer controls

Implement explicit accepted-expert semantics for optimizer, EMA, counters, and diagnostics. Existing `grad is not None` checks are not a freeze stage machine. A blocked expert must have gradients cleared and optimizer/EMA skipped, including existing momentum and weight decay. `combat_expert_lr_mult=0` is not a supported freeze option. Frozen experts still act and supply their frozen value predictions for full-run bootstrap.

Keep `G.IN_COMBAT` routing, complete-trajectory GAE, cross-mode bootstrap, global loss denominators, advantage normalization, independent storage, and atomic publication. Actual primitive gamma is 1.0 and shaping scale 0.25. Do not silently change reward, history features, EMA warm-up, or sampling during the first optimizer comparison.

Use recovered `eta_ref`, `clip_ref`, and KL thresholds:

| First-wave recipe | Isolated change |
|---|---|
| C-ref | Corrected observational diagnostics only |
| C-KL-LR | Per-expert soft KL LR scale; retain original global hard stop and clipping |
| C-CLIP | Separate caps: `clip_ref/sqrt(2)` each for two active blocks, `clip_ref` for a sole active block |
| C-LR25-both | Both expert LRs become `0.25 * eta_ref` |

Per-expert KL uses valid policy rows and the reference behavior/temperature convention without changing loss weighting. Retained scale resets each PPO iteration. No policy rows means no new KL measurement. A later C-KL-STOP can halt all subsequent policy/value/auxiliary updates for one expert while its partner continues; preserve the declared triggering-step timing.

For value-only updates, keep the existing expert LR scale (initially 1) and do not release a guard; no accepted gradients means no optimizer/EMA step. Count clipping blocks after rejected gradients are cleared. The first wave retains whole-minibatch non-finite rejection rather than adding partial acceptance.

Verify single-mode/mixed batches, one/both blocked experts, non-finite handling, a blocked expert with nonzero Adam state, guard-disabled replay, and save/resume. New controls first target the supported eager public learner; teacher/critic/ExIt integration remains separate work.

**Deliverables:** `docs/experiments/c-update-contract.md`, `py/tests/test_specialist_update_controls.py`, `diagnostics/c-update-controls.json`, four resolved configs, and checkpoint/publication regression evidence.

## 3. W2-W3: bounded C-only training and development

First-wave and replication runs initialize both independent experts from S49 EMA with the recovered optimizer/shaping/EMA-age contract. Later best-C continuation needs matched starting pair, optimizer/EMA state, and schedule decisions for candidate and control.

| Stage | Matrix | New decisions |
|---|---|---:|
| C0/reserve | Targeted diagnostics/smoke/rescue, not an automatic extra sweep | At most 2M |
| C1 | 4 C recipes x 2 seeds x 1M | 8M |
| C2 | 1 C innovation + C-ref x 3 new seeds x 3M | 18M |
| C3 | Surviving recipes, normally the same two, x 2 new seeds x 3M | At most 12M |
| **Core / including reserve** | | **38M / 40M** |

Proposed seeds: C1 51001/51002; C2 52001-52003; C3 52004/52005. Check manifest disjointness and register replacements before scoring. Record separate environment, actor, filtering, and PPO-shuffle RNG streams.

Use disjoint opened screen/ranking panels of 256/1,024 seeds. C1 scores only 1M; C2/C3 screen 1M and 3M and send exactly one checkpoint per run to ranking (ties select 3M). A0/A1/C-legacy references run once per panel and are cached. The core schedule costs at most **21,248 games**, plus at most **256 C0 diagnostic games** across all policies/compositions. A rescue's scored games must use reassigned unstarted evaluation slots or a separately registered allocation; the training reserve does not authorize extra selection opportunities.

C1 selects the highest-ranked valid C innovation with C-ref as control; small-screen significance is not required. C2 may retire a recipe for a mean decline of at least 3 pp against C-ref, all three seed differences negative, and a diagnostic paired interval wholly below zero. Uncertain, technically healthy candidates may replicate. After retirement, C-ref may alone complete its five seeds or the wave may stop. Completing C-ref alone adds 6M decisions, 1,024 screen games, and 2,048 ranking games. A replacement innovation cannot be combined with the retired recipe's seeds.

C3 selects the C recipe by five-seed mean, worst seed, inference cost, and recipe ID; then one checkpoint by ranking wins, later milestone, and smaller training seed. Keep a separate research incumbent: compare the wave winner with existing C-base/C-legacy on the same panel/contract, retaining the old incumbent on ties or regressions. Later C-base replaces C-legacy's frozen-reference slot rather than silently adding an evaluation arm. An old incumbent cannot skip the final-cost qualification by retaining that label.

C0/reserve initially permits 4 allocated GPU-hours and 32 allocated CPU-hours on declared comparable hardware. Benchmark C, then register numeric C1-C3 training/evaluation caps using the slowest eligible measured rate plus 25% contingency. Costs include failed jobs and retries. Exhausted caps or retired recipes require a recorded disposition/reallocation of unstarted work, not silent expansion or substitution of an A1 training arm.

**Goals:** G1 targets +1 pp over matched C-ref, without a small-screen significance requirement. G2 justifies final spending when the five-seed development mean is at least +0.5 pp versus same-panel A0, at least 3/5 policies exceed A0, and the chosen checkpoint at least matches A0 and A1-fixed. If unmet, continue the next bounded C hypothesis and retain A0 deployment. Use the canonical plan for exact promotion and reporting rules.

## 4. W4: ordered C exploration

These are future implementation/experiment tasks, not currently available C switches. Run each against its own C-base control using unspent allocations or a newly registered bounded phase.

1. **Frozen A0 teacher:** align routed student public action rows/masks with one frozen teacher. Start policy coefficient 0 versus 0.05, value coefficient 0, no smoothing, fixed schedule. Existing kickstart needs online acting and `confident_keep=1`; both controls must match. C and current mode diagnostics reject teacher integration; extend both, preserve telemetry and teacher immutability, and verify blocked experts receive no teacher update before relaxing checks.
2. **Staged adaptation:** first 10% of the decision budget trains each expert's final two blocks, normalization and full heads, then unfreezes all. Earlier blocks remain separate copies. Freeze their online and EMA tensors/buffers; preserve trained Adam state, register every parameter group, and save stage/clocks. Different EMA initialization/decay is a separate factor.
3. **Value learning:** diagnose fixed-policy complete continuations and same public states. Cross-mode GAE already exists. If supported, add a standalone public critic for two independent actors, with a pinned online/EMA collection source, coherent bundle versions, and separate optimizer/acceptance/compute. No critic gradient flows through actors. Retain actor-local value/auxiliary losses initially and report their calibration separately. The existing privileged critic is not this implementation.
4. **Resource auxiliaries:** validate Feed/max-HP or post-combat potion labels; try one normalized target, coefficient 0 versus 0.01. Mask unavailable deck, temporary effects, ambiguous growth, WIN-terminal HP=0 sentinels, and incomplete post-combat states at caps/truncation. Preserve reward initially. Later potential shaping needs a fixed cross-mode potential, correct discount/terminal handling, and compatible value units/support.
5. **C search and distillation:** adapt simulated-state inference to `RoutedSpireNet.forward_samples()`, coherent pair snapshots and legal public inputs. Ordinary `net(batch)` calls are not C-compatible merely because loading works. Show fixed-C search lift first, then combat-only supervised labels, then route-aware joint PPO/ExIt with expanded mode diagnostics for all exposures and accepted updates. Evaluate the distilled C without search separately.

Coverage and macro-exposure experiments follow diagnosis. Partial sharing is an explicitly different side comparison, not an automatic replacement for independent C. Each negative recipe updates the queue rather than ending the route.

## 5. W5: confirmation and adoption

Freeze one C policy, A0, and A1-fixed before accessing new outcomes. Use a new sealed panel disjoint from all previous training/evaluation/diagnostic seeds. Plan N from paired discordance and joint power for C one percentage point above the stronger frozen reference, preserving joint reference outcomes. Freeze the simulation method/RNG, use 20,000 simulations per candidate N on a 256-seed grid, and require the simulated power's 95% Monte Carlo lower bound to reach 80%. The ceiling is **N=16,384**, or **49,152 games**. If insufficient, resize before opening outcomes or defer; never append after inspecting results.

Jointly bootstrap paired game rows 100,000 times with preregistered RNG/quantiles. Adoption requires both 97.5% one-sided lower bounds, C minus A0 and C minus A1-fixed, above zero. Preserve completed failures/caps and retry only missing infrastructure outcomes. Publish selection/protocol hashes, runtime receipts, raw paired rows, discordance, uncertainty, and resources.

This confirms an exact deployable checkpoint. Five training replicas support development selection/robustness; a method-average claim against A1 needs separate matched training and fresh evaluation. Any supported positive gain can qualify; +1 pp is a planning effect, and 90% policy-only Ironclad A10 is the stretch goal.

## Artifacts and progress

Use `runs/c-specialist/<study-id>/` and preserve previous roots. Publish readable summaries and accessible small manifests beside hashes; identify nonpublic data-store artifacts accurately. Report best C research identity, A0 deployment identity, completed/queued work, all seed outcomes, per-expert exposure/staleness, compute spent/remaining, and the next hypothesis.

Separate implementation, validation, training, and proposal status. Complete telemetry and the C update-contract preflight before starting the four-arm C screen.
