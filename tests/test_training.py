import torch
import torch.nn as nn

from hcat_cd.demo_model import TinyEarlyFusionCD
from hcat_cd.training import HCATConfig, HCATObjective, early_fusion_forward


def test_objective_backpropagates():
    model = TinyEarlyFusionCD(channels_per_date=3)
    clean = (torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16))
    shifted = (torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16))
    target = torch.randint(0, 2, (2, 16, 16))
    objective = HCATObjective(
        nn.CrossEntropyLoss(),
        HCATConfig(),
        forward_fn=early_fusion_forward,
    )
    loss, logs = objective(model, clean, shifted, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert "hcat_loss" in logs and "flip_rate" in logs
    assert any(p.grad is not None for p in model.parameters())
