# Contributing

Contributions are welcome, especially for:

- new physically meaningful acquisition-shift operators;
- additional model adapters;
- multiclass extensions with clearly defined margin semantics;
- tests and documentation improvements.

Please keep contributions small and explicit. New perturbations should include
unit tests for output shape, range, and deterministic replay under a fixed seed.
Changes to HCAT loss semantics should be documented in both code and `docs/`.

Before opening a pull request:

```bash
pip install -e ".[dev]"
pytest
```
