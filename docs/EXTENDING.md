# Extending HCAT

## Add a new structured shift

1. Add the corruption name to `ShiftSpec` validation.
2. Implement its transform inside `StructuredPairPerturber.apply_single`.
3. Keep the transform in raw / reflectance-like space whenever its parameters
   have physical meaning there.
4. Add deterministic tests for shape, range, and repeatability.

## Use multiclass dense prediction

The current public loss intentionally implements binary change/no-change
margins. A multiclass extension should replace the binary alternative class with
an appropriate competing-logit construction, e.g. the strongest non-reference
class. Keep this as an explicit extension rather than silently changing the
binary semantics.

## Use a custom supervised loss

`HCATObjective` accepts any callable of the form:

```python
loss = supervised_loss(logits, target)
```

This can be cross-entropy, Dice, focal loss, or a task-specific combination.

## Use multiple shifted copies

Call the model on multiple independently shifted pairs and average their HCAT
losses. The default implementation uses one shifted copy per clean pair because
it is simple and inexpensive.
