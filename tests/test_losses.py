import torch

from hcat_cd.losses import hcat_margin_loss, flip_rate_upper_bound


def test_zero_loss_when_shifted_margin_exceeds_tau():
    clean = torch.tensor([[[[2.0]], [[0.0]]]])
    shifted = torch.tensor([[[[1.0]], [[0.0]]]])
    loss, stats = hcat_margin_loss(clean, shifted, tau=0.1)
    assert torch.isclose(loss, torch.tensor(0.0))
    assert stats.flip_rate == 0.0


def test_flip_rate_bound_holds_on_sampled_logits():
    clean = torch.tensor([[[[2.0, 2.0]], [[0.0, 0.0]]]])
    shifted = torch.tensor([[[[-1.0, 0.05]], [[1.0, 0.0]]]])
    loss, stats = hcat_margin_loss(clean, shifted, tau=0.1)
    assert stats.flip_rate <= flip_rate_upper_bound(loss, tau=0.1) + 1e-7
