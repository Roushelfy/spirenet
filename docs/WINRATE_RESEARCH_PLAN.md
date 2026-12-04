# Win-rate research: next execution phase

**Status:** planned, following the completed A0/A1/B/C comparison.
**Updated:** 2026-12-04 (America/New_York).
**Branch:** `research/combat-macro-policy`.
**Audited implementation:** `18ca38da759221afed537abfbac62b533fead8e8`.

The authoritative next-stage plan is maintained in the advisor research branch:

**[Win-rate improvement: detailed plan, goals, experiment budgets, and exploration directions](https://github.com/Roushelfy/spire-advisor/blob/research/combat-macro-policy/docs/experiments/winrate-improvement-plan.md)**.

The plan snapshot accompanying this handoff is [advisor commit `7367eaa`](https://github.com/Roushelfy/spire-advisor/blob/7367eaa45c509a0325399adcf7398dde67996039/docs/experiments/winrate-improvement-plan.md). Use the branch link above for later revisions and record the exact plan commit used by each study.

The [completed comparison](https://github.com/Roushelfy/spire-advisor/blob/d2a155548833d4373ede6c926382b5a005c68954/docs/experiments/combat-macro-policy.md#11-completed-ironclad-a10-comparison) reported C 1.23 percentage points below A1. The next phase optimizes complete-run wins; it does not require an independent-expert solution. Keep the original result and artifacts intact.

## Execute in this order

1. **Reconstruct the existing evidence.** Materialize/hash-check `runs/formal-20261204/` summaries, protocol, selection, panel/shard outcomes, pairing/retry audit, and all nine runs' resolved configurations and metrics. Reproduce the reported differences before spending on another large comparison.
2. **Verify real-checkpoint integration.** Use actual S49/Host/public inputs for C and A1-wrapper parity, fixed-replay checkpoint resume, and CUDA Graph weight-publication checks. Synthetic tests alone do not supply this evidence.
3. **Complete the training ledger.** Reuse current `mode_samples`/`experts` fields; add per-expert KL/clip/loss/gradient/LR/displacement and actual unique-row/exposure counts. `samples_seen` is an input-row count, not proof that all rows were backpropagated.
4. **Diagnose behavior by composition.** Compare A1/A1, C-combat/A1-macro, A1-combat/C-macro, and C/C for the three existing training seeds. Use a registered 256-game subset of the opened panel; matching archived reference games can be reused. Two mixed pairs require 1,536 new games. Review paired failures and value handoffs.
5. **Register a bounded screen.** Select at most six configurations including their required controls. The canonical plan proposes two seeds and 0.5M decisions per run, followed by at most three recipes including all required controls at three seeds and 2M decisions. Reduce candidate count when controls differ. These are proposed budgets, not completed jobs.
6. **Replicate and select.** Extend the finalist/control to five seeds, retain all results, and select exact checkpoint/inference identities on development data. Longer training is conditional on useful learning curves.
7. **Confirm on new seeds.** Freeze one deployable challenger, the strongest distinct eligible reference, and A0 before opening a new sealed panel. A single-model control can itself win and become the challenger; it must not be required to beat itself. The primary question concerns those fixed policies; an average-training-method claim is a separate, more expensive analysis.

Use the full plan for phase caps, promotion/stopping rules, panel separation, sample-size planning, and final acceptance. The old 3,356-seed panel is now opened diagnostic material and remains excluded from training/replay; it is not a new final test after tuning.

## Proposed implementation scope

The following are tasks to implement, not new commands supplied by this documentation change:

- `py/scripts/verify_combat_macro_parity.py`
- `py/scripts/verify_specialist_resume.py`
- `py/scripts/audit_effective_samples.py`
- `py/scripts/analyze_handoffs.py`
- `py/scripts/analyze_paired_failures.py`
- Mode-specific learner diagnostics and actual PPO exposure counters.
- Composition checkpoint identities and fixed-checkpoint paired final analysis.
- Only the experimental controls selected after diagnosis, with resume and publication semantics.

Save new results under a new root such as `runs/phase2-winrate/<study-id>/`. Publish readable summaries, small manifests, and accessible artifact locations alongside hashes. Preserve the original `runs/formal-20261204/` evidence.

## Exploration priorities and compatibility

The canonical plan covers conservative continuation/EMA, per-expert update controls, 6+2 partial sharing, public value-estimator alternatives, hard-case training, frozen-teacher regularization, staged adaptation, reward alignment, persistent resources, and public-information search followed by distillation.

- Recover the actual A1/C configuration before choosing LR or other numeric changes.
- The ordinary model already supports hard-case collection, kickstart, and ExIt under their existing restrictions. C currently rejects kickstart, ExIt, and the privileged critic; these are not ready-made C switches.
- Kickstart needs a matched online-acting, `confident_keep=1` control. The plan proposes policy-KL coefficients 0 versus 0.05, with `v_coef=0`. At teacher/student equality the KL gradient is zero; any later gradient-based calibration must follow a counted training-only warm-up and be frozen before scored experiments.
- Partial sharing, public shared critics, fixed-decay EMA initialization, and staged unfreezing require implementation.
- Diagnose permanent resource state before adding rewards. Keep observation migrations and reward changes separate from architecture controls.
- First measure search's complete-run lift with a fixed checkpoint. Only then generate labels and test whether the distilled no-search policy also improves.

The initial stretch target is at least 90% policy-only Ironclad A10 wins, with uncertainty and same-panel references. Any statistically supported smaller improvement can be useful; the plan does not require a one-point gain for adoption. Report training, evaluation, and inference/search costs separately.
