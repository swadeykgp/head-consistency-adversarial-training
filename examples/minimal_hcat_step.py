"""Minimal end-to-end HCAT training step.

Run from the repository root:
    python examples/minimal_hcat_step.py
"""
import torch
import torch.nn as nn

from hcat_cd import HCATConfig, HCATObjective, StructuredPairPerturber, ShiftSpec, early_fusion_forward
from hcat_cd.demo_model import TinyEarlyFusionCD
from hcat_cd.preprocessing import standardize_pair


torch.manual_seed(7)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TinyEarlyFusionCD(channels_per_date=3).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# In a real pipeline these are raw/reflectance-like bitemporal images in [0,1].
raw_t1 = torch.rand(2, 3, 64, 64, device=device)
raw_t2 = torch.rand(2, 3, 64, 64, device=device)
target = torch.randint(0, 2, (2, 64, 64), device=device)

perturber = StructuredPairPerturber()
shifted_raw = perturber.apply_pair(
    raw_t1,
    raw_t2,
    ShiftSpec("drift", "stress", 1.5),
    seed=2489,
)

clean_pair = standardize_pair(raw_t1, raw_t2)
shifted_pair = standardize_pair(*shifted_raw)

objective = HCATObjective(
    criterion,
    HCATConfig(lambda_hcat=0.35, tau=0.10),
    forward_fn=early_fusion_forward,
)

optimizer.zero_grad(set_to_none=True)
loss, logs = objective(model, clean_pair, shifted_pair, target)
loss.backward()
optimizer.step()

print("device:", device)
print("loss:", round(logs["loss"], 6))
print("supervised:", round(logs["supervised_loss"], 6))
print("hcat:", round(logs["hcat_loss"], 6))
print("flip rate:", round(logs["flip_rate"], 6))
