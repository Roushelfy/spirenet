import numpy as np
import pytest
import torch

from spire.mode_diagnostics import LOSS_TERMS, OBJECTIVES, ModeDiagnostics


def diagnostics_for(modes):
    values = np.zeros(len(modes))
    return ModeDiagnostics(torch.nn.Linear(1, 1), np.array(modes), values, torch.from_numpy(values), values)


def record(diagnostics, rows, losses):
    masks = (losses[:, :len(OBJECTIVES)] != 0).unbind(dim=1)
    stats = (torch.ones(len(rows)),) * 4
    diagnostics.micro(np.array(rows), masks, stats, losses.unbind(dim=1))


def test_mode_losses_add_up_and_skipped_steps_only_count_as_backward():
    diagnostics = diagnostics_for([False, True])
    macro = torch.tensor([-1., 2., 3., 0., 5., 6., 7.])
    combat = torch.tensor([8., 9., 10., 11., 0., 13., 14.])
    losses = torch.stack((macro, combat))
    record(diagnostics, [0, 1], losses)
    diagnostics.finish_minibatch(True, {}, 1., 1., ())

    # A second epoch completed one micro-batch before the later non-finite loss.
    record(diagnostics, [0], losses[:1] * 2)
    diagnostics.finish_minibatch(False, {}, None, 1., ())
    record(diagnostics, [1], losses[1:])
    diagnostics.finish_minibatch(True, {}, 1., 1., ())

    modes = diagnostics.result()["modes"]
    for name, expected, backward_repeats, loss_scale, applied_repeats in (
        ("macro", macro, 2, 3, 1),
        ("combat", combat, 2, 2, 2),
    ):
        row = modes[name]
        assert row["weighted_loss_sums"] == dict(zip(LOSS_TERMS, (expected * loss_scale).tolist()))
        assert row["applied_weighted_loss_sums"] == dict(zip(LOSS_TERMS, (expected * applied_repeats).tolist()))
        used = [int(value != 0) for value in expected[:len(OBJECTIVES)]]
        assert row["unique_backward"] == row["unique_applied"] == dict(zip(OBJECTIVES, used))
        assert row["backward_exposures"] == dict(zip(OBJECTIVES, [value * backward_repeats for value in used]))
        assert row["applied_exposures"] == dict(zip(OBJECTIVES, [value * applied_repeats for value in used]))

    global_terms = [sum(mode["weighted_loss_sums"][term] for mode in modes.values()) for term in LOSS_TERMS]
    torch.testing.assert_close(torch.tensor(global_terms), 3 * macro + 2 * combat)
    assert sum(global_terms[:-1]) - global_terms[-1] == (3 * macro + 2 * combat) @ torch.tensor(
        [1., 1., 1., 1., 1., 1., -1.]
    )


@pytest.mark.parametrize("combat", [False, True])
def test_single_mode_keeps_all_loss_keys(combat):
    diagnostics = diagnostics_for([combat])
    record(diagnostics, [0], torch.ones(1, len(LOSS_TERMS)))
    diagnostics.finish_minibatch(True, {}, 1., 1., ())
    modes = diagnostics.result()["modes"]
    for name, present in (("macro", not combat), ("combat", combat)):
        row = modes[name]
        assert row["weighted_loss_sums"] == row["applied_weighted_loss_sums"] == dict.fromkeys(
            LOSS_TERMS, float(present)
        )
