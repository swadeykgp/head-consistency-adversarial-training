# HCAT for Robust Change Detection

**Head-Consistency Adversarial Training (HCAT)** is a lightweight training
strategy for making dense change-detection models more stable under structured
acquisition shifts.

HCAT does **not** change the deployed network. It adds a training-time margin
consistency objective: the class selected by the clean observation is encouraged
to retain a positive decision margin when the same bitemporal input is exposed
to radiometric, illumination, calibration, or optical perturbations.

This repository packages HCAT as a reusable PyTorch component so it can be added
to an existing change-detection pipeline without adopting a specific backbone.

## What this repository provides

- **Model-agnostic HCAT loss** for binary dense change detection.
- **Structured bitemporal perturbations**: low-frequency drift, illumination /
  shadow variation, per-channel calibration variation, and Gaussian blur.
- **Ready-made robustness regimes**: ordinary, activated, extrapolated, and
  composed shifts.
- **Drop-in training objective** for either two-input or early-fusion models.
- **Sample-level stability diagnostics** including clean-to-shift flip rate,
  active hinge fraction, and shifted margin.
- **No inference overhead**: HCAT is used only during training.

![Structured acquisition-shift examples](assets/structured_shift_examples.png)

## Installation

After cloning the repository, install it in editable mode:

```bash
cd hcat-multispectral-change-detection
pip install -e .
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest
```

## Five-minute example

```python
import torch
import torch.nn as nn

from hcat_cd import (
    HCATConfig,
    HCATObjective,
    ShiftSpec,
    StructuredPairPerturber,
    early_fusion_forward,
)

# raw_t1, raw_t2: [B, C, H, W] in [0, 1]
# target:           [B, H, W] with labels {0, 1}

perturber = StructuredPairPerturber()
shifted_raw = perturber.apply_pair(
    raw_t1,
    raw_t2,
    ShiftSpec("drift", "stress", 1.5),
    seed=2489,
)

# Apply your normal preprocessing AFTER the structured shift.
clean_pair = (preprocess(raw_t1), preprocess(raw_t2))
shifted_pair = (preprocess(shifted_raw[0]), preprocess(shifted_raw[1]))

objective = HCATObjective(
    nn.CrossEntropyLoss(),
    HCATConfig(lambda_hcat=0.35, tau=0.10),
    forward_fn=early_fusion_forward,
)

optimizer.zero_grad(set_to_none=True)
loss, logs = objective(model, clean_pair, shifted_pair, target)
loss.backward()
optimizer.step()

print(logs)
```

If your model already uses `model(t1, t2)`, replace `early_fusion_forward` with
`two_input_forward`.

A runnable version is provided in:

```bash
python examples/minimal_hcat_step.py
```

## Core idea

Let `y_hat` be the clean model prediction at a pixel. HCAT evaluates the margin
of that **same clean-selected class** after an acquisition shift and applies a
hinge penalty when the shifted margin falls below `tau`.

```text
clean pair  ----> model ----> clean logits ----> detached clean class
    |                                      
    +--> structured shift --> model ----> shifted logits
                                             |
                                             +--> margin of clean-selected class
                                                        |
                                                   HCAT hinge loss
```

For sampled perturbations, a clean-to-shift decision flip necessarily incurs at
least `tau` hinge loss. This gives the useful empirical relation

```text
flip_rate <= HCAT_loss / tau
```

This is a **sample-level stability relation**, not a formal certificate over
unseen perturbations.

## Structured acquisition shifts

The package implements four shift families that can be applied independently to
the two dates:

| Shift | Effect |
|---|---|
| `drift` | smooth additive low-frequency radiometric field |
| `illumination` | smooth multiplicative illumination / shadow field |
| `calibration` | per-channel gain and offset variation |
| `blur` | reduced effective spatial resolution |

Built-in regimes are available through:

```python
from hcat_cd import (
    ordinary_regime,
    activated_regime,
    extrapolated_regime,
    composite_regime,
)
```

The perturbation engine is channel-count agnostic. It can therefore be used with
RGB, multispectral, or other aligned bitemporal image tensors.

## Integrating HCAT with your own model

### Two-input model

```python
# model(t1, t2) -> [B, 2, H, W]
from hcat_cd import two_input_forward
```

### Early-fusion model

```python
# model(torch.cat([t1, t2], dim=1)) -> [B, 2, H, W]
from hcat_cd import early_fusion_forward
```

### Custom signature

Pass any callable with signature:

```python
forward_fn(model, t1, t2) -> logits
```

This keeps HCAT independent of the network architecture.

## Recommended training workflow

1. Load the aligned clean image pair.
2. Keep a raw / reflectance-like copy in `[0,1]`.
3. Sample one structured shift family and severity.
4. Perturb both dates independently.
5. Apply the same dataset preprocessing to clean and shifted pairs.
6. Compute the normal supervised loss on the clean pair.
7. Add the HCAT margin consistency term from the shifted pair.
8. Backpropagate once through the combined objective.

A common starting configuration is:

```python
HCATConfig(lambda_hcat=0.35, tau=0.10)
```

These are starting values, not universal optima. See
[`docs/TUNING.md`](docs/TUNING.md) when adapting HCAT to another sensor,
dataset, or model family.

## Repository structure

```text
hcat_cd/
  losses.py          # HCAT margin loss and flip-rate bound
  perturbations.py   # structured bitemporal acquisition shifts
  training.py        # model adapters and drop-in training objective
  preprocessing.py   # optional whole-date standardization helper
  evaluation.py      # consistency and binary CD metrics

examples/
  minimal_hcat_step.py
  use_with_your_model.py
  inspect_shift_regimes.py

tests/
  test_losses.py
  test_perturbations.py
  test_training.py

docs/
  DESIGN.md
  TUNING.md
  EXTENDING.md
```

## Design principles

- **Training-time only.** No HCAT layer is inserted into the inference graph.
- **Architecture agnostic.** HCAT acts on binary output logits, not internal
  features.
- **Perturb before normalization.** Physical amplitudes are defined in raw /
  reflectance-like space.
- **Independent dates.** Bitemporal acquisitions receive independent shift
  realizations by default.
- **Explicit scope.** Structured acquisition robustness is distinct from
  semantic-domain generalization and from formal certification.

## Documentation

- [Software design](docs/DESIGN.md)
- [Practical tuning guide](docs/TUNING.md)
- [Extending the package](docs/EXTENDING.md)
- `docs/HCAT_Developer_Handbook.docx` — detailed developer handbook

## Paper

The method was introduced in:

**S. Dey, P. Dasgupta, and P. P. Chakrabarti, “Towards Robust and Efficient
Multispectral Change Detection,” SPAICE 2026.**

DOI: **10.5281/zenodo.24024728**

If you use this software in research, please cite the paper. A machine-readable
citation is included in [`CITATION.cff`](CITATION.cff).

## License

Released under the **Apache License 2.0**. See [`LICENSE`](LICENSE).
