# Repository status and release gate

This repository is a **release candidate reconstructed from the final experiment sources retained during the SPAICE 2026 camera-ready work**. The experiment files are preserved rather than silently rewritten.

## One item must be verified before public release

The recovered OSCD source files use the internal experimental identifiers:

- `encdec` / `EncDec_LiRPA`
- `attunet` / `AttU_Net`
- `falconet` / `FALCONetMHA_LiRPA`

The published SPAICE manuscript uses the paper-facing architecture names **FresUNet, TinyCD, and SS-UNet**. The currently recovered source does not contain enough evidence to safely assert a one-to-one mapping by renaming classes. Therefore this package deliberately keeps the executable source unchanged.

Before making the GitHub repository public, verify one of the following:

1. these internal classes/checkpoints are exactly the implementations used for the paper-facing models, and document the mapping; or
2. replace/add the later final architecture source and checkpoint names that were used for the Zenodo version.

Do **not** rename the classes solely to make the code look like the paper; reproducibility is more important than cosmetic consistency.

## Also choose a code license

The Zenodo paper is CC BY 4.0, but the code needs its own explicit license. No code `LICENSE` file is included in this release candidate.
