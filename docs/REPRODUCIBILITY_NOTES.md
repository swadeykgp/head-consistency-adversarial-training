# Reproducibility notes

## What is included

- exact recovered Python sources for the final baseline audit, matched OSCD fine-tuning suite, and reduced SYSU replication;
- matching Colab notebooks;
- provenance scripts showing the calibration and follow-up stages;
- two paper-facing figures and selected retained result files;
- a developer handbook describing the code path and tuning knobs.

## What is intentionally not included

- OSCD, SYSU-CD, or CropRot imagery;
- pretrained/fine-tuned model checkpoints;
- Google Drive run folders;
- large prediction-mask directories;
- any file whose redistribution rights were not established.

## Expected path assumptions

The recovered scripts were run mainly in Google Colab and contain default paths under `/content/drive/MyDrive/...`. Prefer changing the dataclass configuration fields at the top of each script rather than editing path strings throughout the code.

## Important scientific guardrails

- HCAT is empirical sampled robustness training, **not a formal certificate**.
- Activated perturbation strengths were selected on OSCD development scenes; official OSCD test labels were not used for that selection.
- Ordinary, activated, extrapolated, and composed conditions are controlled stress-test regimes, not a probabilistic model of Sentinel-2 sensor error.
- PGD-AT conclusions are specific to the tested three-step configuration.
- CropRot is a semantic-transfer diagnostic; acquisition robustness does not imply general semantic-domain invariance.
- The reduced SYSU experiment uses an internal pair-level split and should not be described as the official SYSU-CD benchmark protocol.
