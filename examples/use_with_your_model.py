"""Pattern for integrating HCAT into an existing change-detection training loop."""
import torch
import torch.nn as nn

from hcat_cd import (
    HCATConfig,
    HCATObjective,
    StructuredPairPerturber,
    activated_regime,
    two_input_forward,
)


# Replace `model`, `optimizer`, and the batch tensors with your own pipeline.
# This example assumes model(t1, t2) -> [B, 2, H, W].
def train_one_batch(model, optimizer, raw_t1, raw_t2, target, preprocess_fn):
    perturber = StructuredPairPerturber()
    spec = activated_regime()["illumination_activated"]
    shifted_t1, shifted_t2 = perturber.apply_pair(raw_t1, raw_t2, spec, seed=123)

    clean_pair = (preprocess_fn(raw_t1), preprocess_fn(raw_t2))
    shifted_pair = (preprocess_fn(shifted_t1), preprocess_fn(shifted_t2))

    objective = HCATObjective(
        nn.CrossEntropyLoss(),
        HCATConfig(lambda_hcat=0.35, tau=0.10),
        forward_fn=two_input_forward,
    )

    optimizer.zero_grad(set_to_none=True)
    loss, logs = objective(model, clean_pair, shifted_pair, target)
    loss.backward()
    optimizer.step()
    return logs
