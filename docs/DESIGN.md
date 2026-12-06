# HCAT software design

HCAT is packaged as a **training primitive**, not as a fixed network architecture.
The repository therefore separates three concerns:

1. **Structured acquisition shifts** (`hcat_cd.perturbations`)
2. **Decision-margin consistency** (`hcat_cd.losses`)
3. **Training-loop integration** (`hcat_cd.training`)

## Data contract

The perturbation engine expects raw or reflectance-like tensors in `[0,1]` with
shape `[B,C,H,W]`. Perturbations should be applied **before** dataset-specific
normalization. The package never assumes a particular number of channels.

The HCAT objective expects binary segmentation logits with shape `[B,2,H,W]`.
This makes the loss independent of whether the model is U-Net-like, Siamese,
transformer-based, early-fusion, or otherwise.

## Training flow

```text
raw T1, raw T2
    |\
    | \-- structured shift --> shifted T1, shifted T2
    |                           |
preprocess                       preprocess
    |                           |
clean pair                    shifted pair
    |                           |
    +-------- same model -------+
              |       |
        clean logits  shifted logits
              |       |
              |       +--> HCAT margin consistency
              +----------> supervised segmentation loss
                          |
                     weighted sum
```

## Why the clean prediction is detached

HCAT uses the clean model prediction as the reference class and does not allow
the shifted branch to change that reference through the consistency term. This
keeps the regularizer focused on preserving the decision supported by the clean
observation.

## What HCAT does not assume

- no fixed backbone;
- no special attention block;
- no inference-time module;
- no iterative inner maximization;
- no claim of formal certification.

The package is intentionally small so it can be embedded into existing CD code
rather than replacing the user's training stack.
