# C expert update contract

The routed learner uses two independent AdamW optimizers with one PPO loss and the original whole-minibatch denominators. `G.IN_COMBAT` routes the world state, including nested combat choices. GAE runs on the original trajectory before routing, so a combat decision can still bootstrap through subsequent macro play.

Before a step, the learner checks the norm over all backward gradients. Any non-finite loss or gradient rejects the entire minibatch. On a finite minibatch, the learner clears blocked expert gradients and selects the unblocked experts with gradients. This accepted set drives AdamW, EMA and its per-expert clocks, and applied telemetry. An expert without valid policy rows can still be accepted through value and auxiliary gradients. Both experts continue to act and provide bootstrap values. The internal blocked-expert input is available to a future guard or schedule.

| Recipe | PPO setting | Step behavior |
| --- | --- | --- |
| C-ref | `expert_update_control = "global"` (default) | Joint gradient clipping and global soft KL brake |
| C-KL-LR | `expert_update_control = "expert-kl-lr"` | Joint clipping and a separate soft KL brake for each expert |
| C-CLIP | `expert_update_control = "expert-clip"` | Global soft KL brake and independent clipping for each accepted expert |
| C-LR25-both | `lr = 0.0000075` with the default control | A quarter of the recovered C-ref LR, applied to both experts |

C-KL-LR uses the trainer's existing behavior and proximal KL on legal rows that contribute policy loss. The expert mean divides by its own valid policy row count. The retained scale is the minimum of its previous value and `min(1, kl_lr_target / KL)`. An expert with zero valid policy rows retains its scale. Each PPO iteration begins at scale one, including the first iteration after an update-boundary resume. C-CLIP uses `grad_clip / sqrt(2)` when both experts have accepted gradients and `grad_clip` when only one expert does. Both variants retain the same global hard-stop threshold and timing.

Minibatch telemetry records the accepted expert names, each accepted group's effective LR, clip caps, and pre- and post-clip norms. Completed backward rows and losses from a rejected or blocked expert stay in the backward ledger. The applied ledger counts only accepted rows. The existing detached telemetry still reports policy KL, ratios, clipping, and parameter displacement.

Checkpoints preserve the chosen control, both online and EMA experts, AdamW states, expert EMA clocks, and RNG. The default control keeps the older checkpoint configuration format. Weight publication continues to swap the pair at the learner-update boundary.

Each published file carries one pair version and both expert EMA clocks. Learner metrics measure the acting pair's version lag and each expert's optimizer-clock lag against the clocks at the start of the update. A row whose older publication metadata is unavailable contributes to the pair-version count and to the unobserved expert-clock count. The small publication history is saved with the training checkpoint.

Actor reports count generated decisions by public mode and record tracked trajectory drops by reason and mode. Learner and checkpoint reports include the ring's received, accepted, stale-dropped, capacity-dropped and queued counts for the current process lifetime. Learner admission reports confidence-filtered rows separately from rows admitted with an older pair version. The value-only ledger counts backward and applied exposures for rows with a value objective and without a policy objective.

## Frozen A0 policy teacher

The eager C learner supports `ppo.policy_teacher`, a fixed teacher checkpoint loaded from its EMA weights, and `ppo.policy_teacher_coef`, a fixed coefficient for the policy KL. Use the same frozen A0 path in C-T0 and C-T05 with coefficients `0.0` and `0.05`. The zero-coefficient control verifies the teacher identity and runs the original optimizer update without a teacher forward.

With a positive coefficient, the teacher is evaluated on the exact collated public rows seen by each selected expert. Both sets of logits are padded and restored in the same order, and a legal-mask mismatch aborts the update. The loss adds `coef * KL(teacher || student)` over valid PPO policy rows using the original whole-minibatch policy denominator. The teacher supplies neither actions nor values. EMA acting, confidence thinning, reward, GAE and the optimizer settings can stay matched with the preceding C run. C-T05 needs its own throughput reading before formal allocation.

The mode ledger records raw teacher KL, weighted KL sums and teacher-policy exposures. Applied rows follow the same accepted-expert decision as PPO and EMA. The counters store the frozen teacher checkpoint hash, and resume verifies that identity. Tests cover zero-coefficient parity, padded mixed-mode batches, mask mismatch, blocked expert state, frozen teacher tensors and resume.

A new teacher run counts its own environment decisions while inheriting the parent checkpoint's learner update count. Register that count as `initial_updates` on the milestone and pass the same count with `--initial-updates` when freezing it. The receipt must account for every update since the parent checkpoint and include mode diagnostics for every one of those updates before scoring.

The first teacher experiment remains conditional on the wave decision and a registered matched allocation. A code or replay validation yields no complete-run treatment comparison.

The implementation follows the [C specialist improvement plan](https://github.com/Roushelfy/spire-advisor/blob/c94691e27893faef3cc8a004540dcd6696b3917d/docs/experiments/c-specialist-improvement-plan.md).
