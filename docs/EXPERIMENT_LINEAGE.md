# Experiment lineage

The repository contains two layers: the **paper-facing final workflow** and **provenance scripts** retained from the iterative camera-ready experiments.

## Primary workflow

### 1. `src/oscd_baseline_audit_v3_1.py`

Purpose: reproduce and audit the established pretrained OSCD checkpoints before any robustness adaptation.

Main responsibilities:
- locate OSCD and CropRot data;
- load all 13 Sentinel-2 bands in the historical order;
- strictly load three pretrained checkpoints;
- evaluate clean OSCD;
- evaluate ordinary, activated, extrapolated, and composed acquisition shifts;
- evaluate CropRot as a semantic-shift diagnostic;
- save pooled and scene-level metrics, masks, and paper-ready summaries;
- enforce a clean-reproduction gate before robustness fine-tuning.

### 2. `src/oscd_matched_finetune_v3_2.py`

Purpose: perform the matched OSCD robustness comparison starting from the audited checkpoints.

Branches:
- Clean-FT: clean supervised fine-tuning only;
- PhysAug: matched clean/shifted supervised training;
- HCAT: clean supervised training plus clean-decision margin consistency;
- PGD-AT: matched clean/adversarial training with three-step random-start L-infinity PGD.

Key controls:
- same checkpoint per architecture;
- same patch records, shuffle, geometric augmentation, optimizer, schedule, and update count;
- identical sampled structured perturbations for PhysAug and HCAT;
- test/CropRot never used for training or checkpoint selection;
- resumable training and condition-wise evaluation.

### 3. `src/sysu_scale_replication_v3_1.py`

Purpose: larger-sample RGB replication on the available 12,000-pair SYSU-CD training subset.

Final reduced protocol:
- deterministic 7,200 / 2,400 / 2,400 train / validation / held-out split;
- train Standard first and apply a clean-performance gate;
- initialize matched PhysAug and HCAT branches from the same Standard checkpoint;
- freeze OSCD-selected perturbation strengths;
- evaluate clean, four activated single-family shifts, and two composed shifts;
- report pair-macro and pooled metrics.

This is explicitly a scale-oriented replication, not the official SYSU-CD benchmark split and not a cross-region generalization experiment.

## Provenance scripts

- `oscd_hcat_threshold_calibration_v2_3_1.py`: development-only threshold/calibration stage from the earlier rescue pipeline.
- `oscd_hcat_dense_v2_4_faithful.py`: faithful clean-decision HCAT dense implementation and shared warm-start machinery.
- `oscd_hcat_final_factorial_v2_6.py`: development-only activation calibration and matched factorial experiment.
- `oscd_pgd_addon_v2_7.py`: PGD comparison added after the HCAT/PhysAug mechanism was established.
- `croprot_factorial_confirmation_v2_8.py`: CropRot factorial follow-up.
- `croprot_external_ood_oscd_v2_9.py`: external semantic-OOD follow-up.

These files explain how the final protocol evolved; they are not the recommended entry points for a new run.
