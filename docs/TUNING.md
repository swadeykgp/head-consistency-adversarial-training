# Practical tuning guide

## HCAT parameters

### `tau`
The target shifted margin. The default is `0.10`.

- Lower values make the consistency constraint easier to satisfy.
- Higher values push shifted predictions farther from the decision boundary.
- If the HCAT loss is active on almost every pixel for the whole run, reduce
  either `tau`, the shift severity, or `lambda_hcat`.

### `lambda_hcat`
Weight on the HCAT consistency term. The default is `0.35`.

- Increase it when shifted consistency improves too slowly and clean accuracy is
  stable.
- Reduce it when clean-task optimization is being dominated by the consistency
  term.

## Shift strength

Start with `mild` or `moderate` shifts when moving to a new sensor or dataset.
The built-in `activated` regime is a useful stress-test configuration, but it is
not a universal sensor-error model.

## Diagnostics to log

The public objective returns:

- `supervised_loss`
- `hcat_loss`
- `flip_rate`
- `active_fraction`
- `mean_shifted_margin`

A healthy run usually shows decreasing HCAT loss / flip rate while retaining
acceptable clean-task performance.

## Model signatures

Use `two_input_forward` for `model(t1, t2)` networks.
Use `early_fusion_forward` for `model(cat([t1,t2], dim=1))` networks.
For any other signature, pass your own `forward_fn` to `HCATObjective`.
