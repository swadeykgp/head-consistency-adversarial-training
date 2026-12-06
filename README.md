# HCAT: Robust and Efficient Multispectral Change Detection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24024728.svg)](https://doi.org/10.5281/zenodo.24024728)

Research code and reproducibility material for:

> **Towards Robust and Efficient Multispectral Change Detection**  
> Swarnava Dey, Pallab Dasgupta, Partha P. Chakrabarti  
> 3rd Conference on AI in and for Space (SPAICE 2026), Earth Observation oral session.  
> Published on Zenodo: https://zenodo.org/records/24024728

## What this repository studies

The paper targets **acquisition-shift robustness** in dense change detection. The central method, **Head-Consistency Adversarial Training (HCAT)**, keeps the deployed model unchanged and adds a training-time penalty that encourages the class selected on a clean observation to retain a positive decision margin under a sampled structured acquisition shift.

The stress-test families are:

- smooth low-frequency radiometric drift;
- illumination/shadow variation;
- per-band gain/offset calibration variation;
- optical blur.

Evaluation uses ordinary, development-calibrated **activated**, extrapolated, and composed regimes. HCAT is compared with untouched checkpoints, clean fine-tuning, matched physical augmentation, and a three-step norm-bounded PGD-AT reference. CropRot is used only as a small semantic-transfer diagnostic.

**HCAT is an empirical sampled-robustness method, not a formal certificate.**

## Repository map

```text
.
├── src/
│   ├── oscd_baseline_audit_v3_1.py
│   ├── oscd_matched_finetune_v3_2.py
│   └── sysu_scale_replication_v3_1.py
├── notebooks/
│   ├── oscd_baseline_audit_v3_1.ipynb
│   ├── oscd_matched_finetune_v3_2.ipynb
│   └── sysu_scale_replication_v3_1.ipynb
├── provenance/                 # earlier calibration / PGD / CropRot stages
├── scripts/                    # small reproducibility helpers
├── figures/                    # paper-facing visual references
├── reference_results/          # retained small result artifacts
├── docs/
│   ├── EXPERIMENT_LINEAGE.md
│   ├── REPRODUCIBILITY_NOTES.md
│   ├── REPOSITORY_STATUS.md
│   ├── PUBLIC_RELEASE_CHECKLIST.md
│   └── Developer_Handbook_HCAT_SPAICE2026.docx
├── paper/README.md
├── CITATION.cff
└── requirements.txt
```

## Recommended execution order

### A. OSCD baseline audit

Start with:

```bash
python src/oscd_baseline_audit_v3_1.py
```

This stage strictly loads the pretrained checkpoints, reproduces clean OSCD behavior, evaluates the frozen perturbation matrix and CropRot, and creates the clean-reproduction gate required by the matched fine-tuning stage.

Edit the `Config` dataclass near the top of the script to point to your OSCD/CropRot roots and checkpoint search locations.

### B. Matched OSCD fine-tuning

After the baseline audit succeeds:

```bash
python src/oscd_matched_finetune_v3_2.py
```

The script automatically looks for a completed baseline-audit run and imports its exact source snapshot. It trains four matched branches per architecture:

| Branch | Training signal |
|---|---|
| Clean-FT | clean supervised loss only |
| PhysAug | 0.5 clean + 0.5 shifted supervised loss |
| HCAT | clean supervised loss + decision-margin consistency |
| PGD-AT | 0.5 clean + 0.5 adversarial supervised loss |

PhysAug and HCAT use the same deterministic structured shifts, making their comparison the key control for separating **margin regularization** from **perturbation exposure**.

### C. SYSU-CD scale replication

Run:

```bash
python src/sysu_scale_replication_v3_1.py
```

For the final reduced experiment, use the `run_reduced_sysu()` entry point in the script/notebook. It uses the available 12,000-pair training subset with a deterministic 7,200/2,400/2,400 internal split, trains Standard first, then initializes matched PhysAug and HCAT branches from that checkpoint. The OSCD-selected perturbation strengths are kept fixed.

This experiment is **not** the official SYSU-CD benchmark split and should not be described as cross-region generalization.

## HCAT in one equation

For the clean-selected class \(\hat y_x(p)\), HCAT evaluates its margin after a sampled shift \(T(x)\):

\[
\tilde m_x(p)=\tilde z_{\hat y_x(p)}(p)-\tilde z_{1-\hat y_x(p)}(p),
\]

and penalizes margins below \(\tau\):

\[
\mathcal L_{HCAT}=\frac{1}{KHW}\sum_{k,p}\max(0,\tau-\tilde m_x^{(k)}(p)).
\]

A clean-to-shift decision flip implies a non-positive shifted margin, so over the sampled perturbations:

\[
R_{flip}\le \mathcal L_{HCAT}/\tau.
\]

This is a **sample-level stability interpretation**, not a certificate for unseen perturbations.

## Structured perturbation settings

The final workflow uses the following reference levels:

| Regime | Drift | Illumination | Gain | Offset | Blur sigma |
|---|---:|---:|---:|---:|---:|
| Mild | 0.010 | 0.05 | 0.020 | 0.005 | 0.50 px |
| Moderate | 0.025 | 0.10 | 0.040 | 0.010 | 0.80 px |
| Reference stress | 0.050 | 0.18 | 0.080 | 0.020 | 1.20 px |

Development-only calibration selected multipliers of **1.5x for drift** and **2.5x for illumination, calibration, and blur**. Extrapolated tests use 1.25x the activated level. The two composed tests are drift+calibration and illumination+blur.

## Installation

A minimal environment is:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/check_environment.py
```

The original workflow was Colab-oriented and GPU acceleration is strongly recommended for the full training runs.

## Data and checkpoints

Datasets and checkpoints are intentionally not committed. The scripts expect:

- OSCD multispectral scenes with the historical `train.txt` / `test.txt` layout;
- the six-pair CropRot diagnostic dataset when semantic-transfer evaluation is enabled;
- SYSU-CD imagery/labels for the scale replication;
- the pretrained OSCD checkpoints required by the baseline audit.

See `docs/REPRODUCIBILITY_NOTES.md` and `docs/REPOSITORY_STATUS.md` before publishing the repository.

## Important release note

The recovered final experiment sources still contain internal architecture identifiers/classes that do not yet safely establish a one-to-one textual mapping to the paper-facing names used in the published manuscript. The exact code is therefore preserved rather than cosmetically renamed. **Verify the final architecture/checkpoint mapping before making the repository public.** Details are in `docs/REPOSITORY_STATUS.md`.

## Figures

The repository includes the input-side perturbation atlas and the architecture-averaged severity profile under `figures/`.

## Citation

```bibtex
@inproceedings{dey2026robust_multispectral_cd,
  author = {Dey, Swarnava and Dasgupta, Pallab and Chakrabarti, Partha P.},
  title = {Towards Robust and Efficient Multispectral Change Detection},
  booktitle = {3rd Conference on AI in and for Space (SPAICE 2026)},
  year = {2026},
  doi = {10.5281/zenodo.24024728}
}
```

## License

The paper on Zenodo is licensed CC BY 4.0. A separate **code license has not been selected in this release candidate**; please add one that matches your ownership and institutional requirements before public release.
